"""Spline-edge networks for line 9 (TNNLS draft).

Public-knowledge implementation written from scratch (JAX). Three model families:
  * rc   : range-closed spline network (ours). Edge phi(x) = sum_k c_k B_k(x),
           coefficients kept in [-1, 1], convex (softmax-weighted) aggregation
           over inputs (uniform weights = mean), so every
           hidden value stays in the grid [-1, 1]. Affine output head.
  * kan  : KAN-style baseline. phi(x) = w_b * silu(x) + w_s * sum_k c_k B_k(x),
           sum aggregation, fixed grid on [-1, 1] extended by p knots each side
           (as in Liu et al. 2024); hidden values may leave the grid.
  * mlp  : SiLU multilayer perceptron.
Uniform knots, degree p, G intervals on [-1, 1]; nb = G + p basis functions.
"""
from functools import partial
import math
import jax
import jax.numpy as jnp
import numpy as np

import os
jax.config.update("jax_enable_x64", os.environ.get("L9_X64", "0") == "1")


# ----------------------------------------------------------------- B-splines
def knots(G, p):
    h = 2.0 / G
    return -1.0 + h * (jnp.arange(G + 2 * p + 1) - p)


def bspline_basis(x, G, p):
    """Cox-de Boor on uniform extended knots. x: (...,). Returns (..., G+p)."""
    t = knots(G, p)
    x = x[..., None]
    B = ((x >= t[:-1]) & (x < t[1:])).astype(x.dtype)
    for k in range(1, p + 1):
        left = (x - t[: -(k + 1)]) / (t[k:-1] - t[: -(k + 1)]) * B[..., :-1]
        right = (t[k + 1:] - x) / (t[k + 1:] - t[1:-k]) * B[..., 1:]
        B = left + right
    return B  # (..., G+p)


def periodic_basis(theta, c, k):
    """Uniform periodic B-spline basis of degree k with c control points.
    theta in radians (any real). Returns (..., c). Partition of unity, and each
    basis averages to 1/c over a period."""
    u = (theta / (2 * jnp.pi)) * c  # in control-point units
    u = jnp.mod(u, c)
    # cardinal B-spline of degree k centred so basis j peaks near u = j
    j = jnp.arange(c)
    out = 0.0
    for wrap in (-1, 0, 1):
        d = u[..., None] - j - wrap * c + (k + 1) / 2.0
        out = out + cardinal_bspline(d, k)
    return out


def cardinal_bspline(x, k):
    """Cardinal B-spline of degree k supported on [0, k+1] (closed form)."""
    s = 0.0
    for i in range(k + 2):
        s = s + ((-1) ** i) * math.comb(k + 1, i) * jnp.clip(x - i, 0.0, None) ** k
    return s / math.factorial(k)


# ----------------------------------------------------------------- models
def init_rc(key, widths, G, p, scale=0.5):
    params = {"C": [], "W": [], "alpha": None, "beta": None}
    for i in range(len(widths) - 1):
        params["W"].append(jnp.zeros((widths[i + 1], widths[i])))  # softmax logits
        key, sub = jax.random.split(key)
        nb = G + p
        # start near a random linear edge plus small noise, inside the box
        slope = jax.random.uniform(sub, (widths[i + 1], widths[i], 1), minval=-scale, maxval=scale)
        grid_pts = jnp.linspace(-1, 1, nb)[None, None, :]
        key, sub = jax.random.split(key)
        noise = 0.05 * jax.random.normal(sub, (widths[i + 1], widths[i], nb))
        params["C"].append(jnp.clip(slope * grid_pts + noise, -1, 1))
    params["alpha"] = jnp.ones((widths[-1],))
    params["beta"] = jnp.zeros((widths[-1],))
    return params


def rc_hidden(params, x, G, p):
    """Returns list of layer outputs (before the affine head). x in [-1,1]^d."""
    h = x
    outs = []
    for C, Wl in zip(params["C"], params["W"]):
        B = bspline_basis(h, G, p)              # (N, n_in, nb)
        w = jax.nn.softmax(Wl, axis=1)          # convex weights per output node
        h = jnp.einsum("nib,oib,oi->no", B, C, w)   # convex aggregation
        outs.append(h)
    return outs


def rc_forward(params, x, G, p):
    return rc_hidden(params, x, G, p)[-1] * params["alpha"] + params["beta"]


def project_rc(params):
    params = dict(params)
    params["C"] = [jnp.clip(C, -1.0, 1.0) for C in params["C"]]
    return params


def init_kan(key, widths, G, p):
    params = {"C": [], "wb": [], "ws": []}
    for i in range(len(widths) - 1):
        key, s1, s2 = jax.random.split(key, 3)
        nb = G + p
        params["C"].append(0.1 * jax.random.normal(s1, (widths[i + 1], widths[i], nb)))
        params["wb"].append(jax.random.uniform(s2, (widths[i + 1], widths[i]), minval=-1, maxval=1) / math.sqrt(widths[i]))
        params["ws"].append(jnp.ones((widths[i + 1], widths[i])))
    return params


def kan_hidden(params, x, G, p):
    h = x
    outs = []
    for C, wb, ws in zip(params["C"], params["wb"], params["ws"]):
        B = bspline_basis(h, G, p)
        spl = jnp.einsum("nib,oib->noi", B, C)
        h = jnp.sum(ws[None] * spl + wb[None] * jax.nn.silu(h)[:, None, :], axis=-1)
        outs.append(h)
    return outs


def kan_forward(params, x, G, p):
    return kan_hidden(params, x, G, p)[-1]


def init_mlp(key, widths):
    params = []
    for i in range(len(widths) - 1):
        key, sub = jax.random.split(key)
        W = jax.random.normal(sub, (widths[i], widths[i + 1])) * math.sqrt(2.0 / widths[i])
        params.append((W, jnp.zeros(widths[i + 1])))
    return params


def mlp_forward(params, x):
    h = x
    for W, b in params[:-1]:
        h = jax.nn.silu(h @ W + b)
    W, b = params[-1]
    return h @ W + b


def n_params(params):
    return int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(params)))


# ----------------------------------------------------------------- penalties and bounds
def diff_q(C, q):
    D = C
    for _ in range(q):
        D = D[..., 1:] - D[..., :-1]
    return D


def curvature_penalty(Cs, G):
    """Second-difference energy h^-3 ||Delta^2 c||^2 summed over edges
    (proportional to integrated squared curvature within a factor of six for
    cubic B-splines, per Bagrow 2026, Lemma B.7; that constant is theirs, not
    re-derived here)."""
    h = 2.0 / G
    return sum(jnp.sum(diff_q(C, 2) ** 2) for C in Cs) * h ** -3


def layer_derivative_bounds(C, G, p, qmax=3, W=None):
    """a_q = max_j sum_i w_ji * h^-q * ||Delta^q c_ji||_inf, q = 1..qmax (q <= p).
    For convex aggregation the layer's q-th derivative (as a q-linear map from
    l_inf to l_inf) is bounded by a_q (Proposition 2 + Lemma 3). With W=None
    the weights are uniform (mean aggregation)."""
    h = 2.0 / G
    n_out, n_in = C.shape[0], C.shape[1]
    w = jnp.full((n_out, n_in), 1.0 / n_in) if W is None else jax.nn.softmax(W, axis=1)
    out = []
    for q in range(1, qmax + 1):
        e = jnp.max(jnp.abs(diff_q(C, q)), axis=-1) * h ** -q   # per-edge bound (n_out, n_in)
        out.append(float(jnp.max(jnp.sum(w * e, axis=1))))
    return out


def compose_bounds(inner, outer):
    """Faa di Bruno bound for M_q(outer o inner), q = 1..3.
    inner = (f1, f2, f3), outer = (g1, g2, g3)."""
    f1, f2, f3 = inner
    g1, g2, g3 = outer
    return (g1 * f1,
            g1 * f2 + g2 * f1 ** 2,
            g1 * f3 + 3 * g2 * f1 * f2 + g3 * f1 ** 3)


def rc_network_bounds(params, G, p):
    """Certified sup-norm bounds (M1, M2, M3) on derivatives of the output,
    inputs and outputs measured in l_inf, including the affine head."""
    M = None
    for C, Wl in zip(params["C"], params["W"]):
        a = layer_derivative_bounds(C, G, p, W=Wl)
        M = tuple(a) if M is None else compose_bounds(M, a)
    amax = float(jnp.max(jnp.abs(params["alpha"])))
    return tuple(amax * m for m in M)


def zhang_zhou_measure(params, G, p):
    """Earlier variant of Zhang and Zhou's complexity measure (arXiv 2410.08026),
    kept so that older results can be reproduced. It is NOT their definition:
    (prod over all layers of rho_j)^{2/3} * sum_i (B_i c_i)^{2/3}, with B_i the
    largest row l1 norm of layer i's coefficients, c_i = 2p/h, rho_j the rc
    bound a_1, and no input or offset term. zhang_zhou_exact follows their
    Section 2.2 and is the one reported in the paper."""
    h = 2.0 / G
    rhos, terms = [], []
    for C, Wl in zip(params["C"], params["W"]):
        rhos.append(layer_derivative_bounds(C, G, p, 1, W=Wl)[0])
        Bi = float(jnp.max(jnp.sum(jnp.abs(C), axis=(1, 2))))  # l1 per output row (convex weights <= 1)
        ci = 2 * p / h
        terms.append((Bi * ci) ** (2.0 / 3.0))
    return float(np.prod(rhos)) ** (2.0 / 3.0) * float(sum(terms))



def zhang_zhou_exact(params, G, p, d):
    """Zhang and Zhou's complexity measure (arXiv 2410.08026v2, Section 2.2),
    tilde alpha = sum_i alpha_i with
      alpha_i = B_i^{2/3} c_i^{2/3} (prod_{j=i+1}^L rho_j)^{2/3}
                * (C sum_{j=0}^{i-1} prod_{k=i-j+1}^{i} rho_k + D prod_{k=1}^{i} rho_k)^{2/3},
    written for a range-closed network in their form psi_j(x) = sum beta g(x):
    each spline layer has beta_{j,(i,k)} = w_ji c_jik and g_{j,(i,k)}(x) = B_k(x_i);
    the affine head is one more layer with g_j(y) = y_j and beta = alpha.
      B_l   = entrywise l1 norm of the betas (their Assumption 2);
      c_l   = 2p / Delta with Delta = max_j (xi_{j+p} - xi_j) = p h (their Remark 3),
              and 1 for the head's linear basis;
      rho_l = an l2 Lipschitz bound of the layer: the spectral norm of the
              nonnegative matrix w_ji * sup|phi'_ji|, which bounds every Jacobian
              entrywise; |alpha| for the head;
      C     = max_l ||Psi_l(0)||_2;  D = sqrt(d), since inputs lie in [-1, 1]^d."""
    h = 2.0 / G
    Bs, cs, rhos, Cs = [], [], [], []
    x0 = None
    for C, Wl in zip(params["C"], params["W"]):
        w = np.asarray(jax.nn.softmax(Wl, axis=1))
        Cn = np.asarray(C)
        Bs.append(float(np.sum(np.abs(w[:, :, None] * Cn))))
        cs.append(2.0 * p / (p * h))
        e1 = np.max(np.abs(np.asarray(diff_q(C, 1))), axis=-1) / h       # sup |phi'| per edge
        rhos.append(float(np.linalg.norm(w * e1, 2)))
        z = jnp.zeros((1, Cn.shape[1]))
        Bz = np.asarray(bspline_basis(z, G, p))[0]                       # (n_in, nb)
        psi0 = np.einsum("ib,oib,oi->o", Bz, Cn, w)
        Cs.append(float(np.linalg.norm(psi0)))
    a = np.asarray(params["alpha"]); b = np.asarray(params["beta"])
    Bs.append(float(np.sum(np.abs(a)))); cs.append(1.0)
    rhos.append(float(np.max(np.abs(a)))); Cs.append(float(np.linalg.norm(b)))
    L = len(Bs); Cmax = max(Cs); D = float(np.sqrt(d))
    total = 0.0
    for i in range(1, L + 1):                      # layers numbered 1..L as in the paper
        later = float(np.prod(rhos[i:]))           # prod_{j=i+1}^L rho_j
        acc = 0.0
        for j in range(0, i):                      # sum_{j=0}^{i-1} prod_{k=i-j+1}^{i} rho_k
            acc += float(np.prod(rhos[i - j:i]))   # rho_{i-j+1..i} -> indices i-j..i-1
        bracket = Cmax * acc + D * float(np.prod(rhos[:i]))
        total += (Bs[i - 1] * cs[i - 1]) ** (2 / 3) * later ** (2 / 3) * bracket ** (2 / 3)
    return total

# ----------------------------------------------------------------- measured derivatives
def measured_derivatives(f, X, order3=True):
    """For scalar f: R^d -> R, at points X, compute
       m1 = ||grad f||_1, m2 = max_{u,v in {+-1}^d} u^T H v,
       m3 = max_{u,v,w in {+-1}^d} T[u,v,w].
    These equal the l_inf -> R operator norms (multilinear forms attain the
    max over the box at vertices). Returns maxima over X (lower bounds on sup)."""
    d = X.shape[1]
    signs = jnp.array(np.array(np.meshgrid(*[[-1.0, 1.0]] * d)).reshape(d, -1).T)
    g = jax.vmap(jax.grad(f))(X)
    m1 = float(jnp.max(jnp.sum(jnp.abs(g), axis=1)))
    H = jax.vmap(jax.hessian(f))(X)  # (N, d, d)
    uHv = jnp.einsum("ui,nij,vj->nuv", signs, H, signs)
    m2 = float(jnp.max(uHv))
    m3 = None
    if order3:
        T = jax.vmap(jax.jacfwd(jax.hessian(f)))(X)  # (N, d, d, d)
        val = jnp.einsum("ui,nijk->nujk", signs, T)
        val = jnp.einsum("nujk,vj->nuvk", val, signs)
        val = jnp.einsum("nuvk,wk->nuvw", val, signs)
        m3 = float(jnp.max(val))
    return m1, m2, m3


def rc_directional_bounds(params, G, p, input_index):
    """Bounds (M1, M2, M3) on derivatives along one input coordinate e_i
    (D^q f[e_i, ..., e_i]). Lemma 3 with v = e_i: the first layer contributes
    only the edges leaving input i, a'_q = max_j w_ji e_q(phi_ji); later layers
    use the full layer bounds. Valid because Faa di Bruno applied to the curve
    t -> f(x + t e_i) only needs the first layer's derivatives along e_i."""
    h = 2.0 / G
    M = None
    for li, (C, Wl) in enumerate(zip(params["C"], params["W"])):
        if li == 0:
            w = jax.nn.softmax(Wl, axis=1)[:, input_index]
            a = [float(jnp.max(w * jnp.max(jnp.abs(diff_q(C[:, input_index, :], q)), axis=-1) * h ** -q)) for q in (1, 2, 3)]
            M = tuple(a)
        else:
            M = compose_bounds(M, layer_derivative_bounds(C, G, p, W=Wl))
    amax = float(jnp.max(jnp.abs(params["alpha"])))
    return tuple(amax * m for m in M)


# ----------------------------------------------------------------- sigmoid-wrapped KAN baseline
# Design of Southworth, McBride and Lu (arXiv 2612.35972): spline edges with no
# base branch, sum aggregation, a logistic sigmoid after every hidden layer so
# every layer's inputs lie in its spline domain. Their grid is on [0, 1]; we use
# the equivalent u = 2 sigma(z) - 1 on our [-1, 1] grid. LSUV-style rescaling
# at init (hidden output std 0.5, output std 0.1), as they describe.
def init_sig(key, widths, G, p):
    """Smooth start: each edge begins as a random straight line plus small
    noise (Southworth et al. get smooth starts by initializing on a 3-interval
    grid and refining; we use one fixed grid, so we start from lines instead).
    lsuv_sig then rescales each layer."""
    params = {"C": []}
    grid_pts = jnp.linspace(-1, 1, G + p)[None, None, :]
    for i in range(len(widths) - 1):
        key, s1, s2 = jax.random.split(key, 3)
        slope = jax.random.normal(s1, (widths[i + 1], widths[i], 1))
        noise = 0.05 * jax.random.normal(s2, (widths[i + 1], widths[i], G + p))
        params["C"].append((slope * grid_pts + noise) / math.sqrt(widths[i]))
    return params


def lsuv_sig(params, X, G, p):
    h = X
    Cs = []
    for li, C in enumerate(params["C"]):
        B = bspline_basis(h, G, p)
        z = jnp.einsum("nib,oib->no", B, C)
        target = 0.1 if li == len(params["C"]) - 1 else 0.5
        C = C * (target / (jnp.std(z, axis=0) + 1e-8))[:, None, None]
        Cs.append(C)
        z = jnp.einsum("nib,oib->no", B, C)
        h = 2 * jax.nn.sigmoid(z) - 1
    return {"C": Cs}


def sig_hidden(params, x, G, p):
    h = x
    outs = []
    L = len(params["C"])
    for li, C in enumerate(params["C"]):
        B = bspline_basis(h, G, p)
        z = jnp.einsum("nib,oib->no", B, C)
        h = z if li == L - 1 else 2 * jax.nn.sigmoid(z) - 1
        outs.append(h)
    return outs


def sig_forward(params, x, G, p):
    return sig_hidden(params, x, G, p)[-1]


# derivative bounds of u(z) = 2 sigma(z) - 1: 2 * (1/4, sqrt(3)/18, 1/8)
SQUASH_BOUNDS = (0.5, 2 * math.sqrt(3) / 18, 0.25)


def sig_network_bounds(params, G, p):
    """Remark 1: certified (M1, M2, M3) for the sigmoid-wrapped KAN (sum
    aggregation, so layer bounds carry the sum over inputs, i.e. weights 1)."""
    M = None
    L = len(params["C"])
    for li, C in enumerate(params["C"]):
        h = 2.0 / G
        a = [float(jnp.max(jnp.sum(jnp.max(jnp.abs(diff_q(C, q)), axis=-1) * h ** -q, axis=1))) for q in (1, 2, 3)]
        M = tuple(a) if M is None else compose_bounds(M, a)
        if li < L - 1:
            M = compose_bounds(M, SQUASH_BOUNDS)
    return M
