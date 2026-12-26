"""E8: certified l_inf robustness on MNIST (LeCun et al., 1998 [UNCHECKED]),
fetched from OpenML (mnist_784) and cached in data/mnist.npz.

Same methods, bounds and checks as E7b/E7c (exp_robust2.py, exp_robust3.py),
scaled to MNIST with mini-batch training:
  rc-ibp   range-closed spline network [784, 16, 16, 10], interval-bound training
           (Remark 2 intervals intersected with centre +- slope x half-width);
           certified if the interval margin > 0 or the Lipschitz radius > eps
  mlp-ibp  ReLU MLP [784, 64, 64, 10], interval-bound training (Gowal et al.,
           2018 [UNCHECKED]); certified by interval bounds
  mlp-lip  l_inf 1-Lipschitz MLP [784, 64, 64, 10] (column-l1-normalized
           weights, MaxMin; Anil et al., 2019 [UNCHECKED]); certified radius
The Lipschitz-penalty families (rc+cert, sig+cert, mlp+cert) are left out:
an l1 gradient bound over 784 inputs certifies almost nothing on MNIST.

Data: pixels / 127.5 - 1, so inputs lie in [-1, 1]; perturbations stay in
[-1, 1]^784. eps here is in these units: eps 0.2 is 0.1 in [0, 1] pixel units,
eps 0.6 is 0.3. Splits: a training subset of N_TRAIN images and a validation
set of 2,000 images, both drawn (seeded) from the 60,000 standard training
images; test = the 10,000 standard test images. Each hyperparameter value is
trained once; analyze_mnist.py picks, per family and per radius, the value with
the best validation certified accuracy at that radius.
Usage: python3 -I exp_mnist.py MODEL OUTDIR [steps] [seed] [n_train]
  MODEL in {rc-ibp, mlp-ibp, mlp-lip, mlp-ibp-wide, mlp-lip-wide}"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
import optax
from splines import init_rc, rc_forward, project_rc, init_mlp, n_params, bspline_basis
from local_bounds import rc_node_bounds, cell_boxes

HERE = os.path.dirname(os.path.abspath(__file__))
G, p = 10, 3
h = 2.0 / G
EPS = [0.05, 0.1, 0.2, 0.4, 0.6]
TRAIN_EPS = [float(v) for v in os.environ.get("L9_TRAIN_EPS", "0.1,0.2,0.4").split(",")]
LIP_SCALES = [float(v) for v in os.environ.get("L9_LIP_SCALES", "2,8,32,128").split(",")]
TAG = os.environ.get("L9_TAG", "")   # E8c: radius 0.3 runs use L9_TRAIN_EPS=0.6,0.8 L9_LIP_SCALES=0.5,1 L9_TAG=_r03
BATCH = 64
EVAL_CHUNK = 250
WIDE = 200   # [784, 200, 200, 10]: 199,210 params, about the RC network's count


def load(seed, n_train):
    z = np.load(os.path.join(HERE, "..", "data", "mnist.npz"))
    X = (z["X"].astype(np.float32) / 127.5 - 1.0)
    y = z["y"].astype(np.int64)
    rng = np.random.default_rng(5000 + seed)
    idx = rng.permutation(60000)
    tr, va = idx[:n_train], idx[n_train:n_train + 2000]
    te = np.arange(60000, 70000)
    return [(X[s], y[s]) for s in (tr, va, te)]


def ce(logits, y):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], 1))


# ----------------------------------------------------------------- range-closed network
def window_mask(lo, hi, nb):
    ma = jnp.clip(jnp.floor((lo - 1e-7 + 1.0) / h), 0, G - 1) + p
    mb = jnp.clip(jnp.floor((hi + 1e-7 + 1.0) / h), 0, G - 1) + p
    k = jnp.arange(nb)
    return (k >= (ma - p)[..., None]) & (k <= mb[..., None])


def _edge_bounds(Cb, m, Bc, r):
    emin = jnp.min(jnp.where(m, Cb, jnp.inf), axis=-1)
    emax = jnp.max(jnp.where(m, Cb, -jnp.inf), axis=-1)
    dm = m[..., 1:] & m[..., :-1]
    slope = jnp.max(jnp.where(dm, jnp.abs(Cb[..., 1:] - Cb[..., :-1]), 0.0), axis=-1) / h
    v = jnp.sum(Bc * Cb, axis=-1)
    return jnp.maximum(emin, v - slope * r), jnp.minimum(emax, v + slope * r)


def rc_ibp_margin(P, X, y, eps):
    lo, hi = jnp.clip(X - eps, -1, 1), jnp.clip(X + eps, -1, 1)
    for li in range(len(P["C"]) - 1):
        C, w = P["C"][li], jax.nn.softmax(P["W"][li], axis=1)
        m = window_mask(lo, hi, C.shape[-1])[:, None, :, :]
        c, r = (lo + hi) / 2, (hi - lo) / 2
        Bc = bspline_basis(c, G, p)[:, None, :, :]
        elo, ehi = _edge_bounds(C[None], m, Bc, r[:, None, :])
        lo, hi = jnp.einsum("noi,oi->no", elo, w), jnp.einsum("noi,oi->no", ehi, w)
        lo, hi = jnp.clip(lo, -1, 1), jnp.clip(hi, -1, 1)
    C, w = P["C"][-1], jax.nn.softmax(P["W"][-1], axis=1)
    A = (P["alpha"][:, None, None] * w[:, :, None]) * C
    D = A[y][:, None] - A[None]
    m = window_mask(lo, hi, C.shape[-1])[:, None, :, :]
    c, r = (lo + hi) / 2, (hi - lo) / 2
    Bc = bspline_basis(c, G, p)[:, None, :, :]
    dmin = _edge_bounds(D, m, Bc, r[:, None, :])[0].sum(-1)
    out = dmin + P["beta"][y][:, None] - P["beta"][None]
    return out.at[jnp.arange(len(y)), y].set(0.0)


def rc_L(P):
    Pn = jax.tree_util.tree_map(lambda a: np.asarray(a, dtype=np.float64), P)
    return rc_node_bounds(Pn, G, p, cell_boxes(Pn["C"][0].shape[1], 1), reduce=False)[0][0]


# ----------------------------------------------------------------- MLPs
def relu_fwd(P, X):
    hh = X
    for W, b in P[:-1]:
        hh = jax.nn.relu(hh @ W + b)
    W, b = P[-1]
    return hh @ W + b


def ibp_margin_lower(P, X, y, eps):
    lo, hi = jnp.clip(X - eps, -1, 1), jnp.clip(X + eps, -1, 1)
    for W, b in P[:-1]:
        c, r = (lo + hi) / 2, (hi - lo) / 2
        c2, r2 = c @ W + b, r @ jnp.abs(W)
        lo, hi = jax.nn.relu(c2 - r2), jax.nn.relu(c2 + r2)
    W, b = P[-1]
    c, r = (lo + hi) / 2, (hi - lo) / 2
    Wd = W.T[y][:, :, None] - W[None]
    bd = b[y][:, None] - b[None]
    return jnp.einsum("nh,nhc->nc", c, Wd) + bd - jnp.einsum("nh,nhc->nc", r, jnp.abs(Wd))


def lip_norm(W):
    return W / jnp.maximum(1.0, jnp.sum(jnp.abs(W), axis=0, keepdims=True))


def maxmin(hh):
    a, b = hh[..., 0::2], hh[..., 1::2]
    return jnp.concatenate([jnp.maximum(a, b), jnp.minimum(a, b)], axis=-1)


def lip_fwd(P, X, scale):
    hh = X
    for W, b in P[:-1]:
        hh = maxmin(hh @ lip_norm(W) + b)
    W, b = P[-1]
    return scale * (hh @ lip_norm(W) + b)


def lip_L(P, scale):
    s = 1.0
    for W, b in P[:-1]:
        s *= float(jnp.max(jnp.sum(jnp.abs(lip_norm(W)), axis=0)))
    W, b = P[-1]
    return scale * s * np.asarray(jnp.sum(jnp.abs(lip_norm(W)), axis=0), dtype=np.float64)


def radii(logits, y, L):
    logits = np.asarray(logits, dtype=np.float64)
    n, C = logits.shape
    fy = logits[np.arange(n), y]
    r = np.full(n, np.inf)
    for k in range(C):
        rk = (fy - logits[:, k]) / (L[y] + L[k])
        r = np.where(k == y, r, np.minimum(r, rk))
    return np.where(logits.argmax(1) == y, r, -1.0)


# ----------------------------------------------------------------- training
def train(model, Xtr, ytr, hyper, seed, steps):
    key = jax.random.PRNGKey(seed)
    # radius schedule: clean until RAMP_START, linear ramp to RAMP_END (fractions of steps); default 0 to 0.5
    r0 = int(float(os.environ.get("L9_RAMP_START", "0")) * steps)
    r1 = int(float(os.environ.get("L9_RAMP_END", "0.5")) * steps)
    if model == "rc-ibp":
        P = init_rc(key, [784, 16, 16, 10], G, p)
        P["alpha"] = 4.0 * P["alpha"]
        fwd = lambda P, X: rc_forward(P, X, G, p)
        proj, lr, marg = project_rc, 1e-1, rc_ibp_margin
    elif model.startswith("mlp-ibp"):
        P = init_mlp(key, [784, WIDE, WIDE, 10] if model.endswith("wide") else [784, 64, 64, 10])
        fwd, proj, lr, marg = relu_fwd, (lambda P: P), 3e-3, ibp_margin_lower
    else:
        P = init_mlp(key, [784, WIDE, WIDE, 10] if model.endswith("wide") else [784, 64, 64, 10])
        fwd = lambda P, X, sc=hyper: lip_fwd(P, X, sc)
        proj, lr, marg = (lambda P: P), 3e-3, None
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.01))
    s = opt.init(P)

    def loss(P, X, y, t):
        clean = ce(fwd(P, X), y)
        if marg is None:
            return clean
        frac = jnp.clip((t - r0) / max(r1 - r0, 1), 0.0, 1.0)
        e, kappa = hyper * frac, 1.0 - 0.5 * frac
        return kappa * clean + (1 - kappa) * ce(-marg(P, X, y, e), y)

    @jax.jit
    def step(P, s, X, y, t):
        g = jax.grad(loss)(P, X, y, t)
        u, s = opt.update(g, s, P)
        return proj(optax.apply_updates(P, u)), s

    rng = np.random.default_rng(7000 + seed)
    n = len(ytr)
    perm, pos = rng.permutation(n), 0
    for t in range(steps):
        if pos + BATCH > n:
            perm, pos = rng.permutation(n), 0
        b = perm[pos:pos + BATCH]
        pos += BATCH
        P, s = step(P, s, jnp.asarray(Xtr[b]), jnp.asarray(ytr[b]), float(t))
    return P, fwd, marg


def chunked(fn, X, *rest):
    outs = [np.asarray(fn(jnp.asarray(X[i:i + EVAL_CHUNK]), *[r[i:i + EVAL_CHUNK] for r in rest]))
            for i in range(0, len(X), EVAL_CHUNK)]
    return np.concatenate(outs)


def pgd_ok(fwd, P, X, y, eps, steps=20, seed=0):
    g = jax.jit(jax.grad(lambda Z, yy: ce(fwd(P, Z), yy) * len(yy)))
    f = jax.jit(lambda Z: jnp.argmax(fwd(P, Z), 1))
    key = jax.random.PRNGKey(seed)
    out = []
    for i in range(0, len(X), EVAL_CHUNK):
        x0, yy = jnp.asarray(X[i:i + EVAL_CHUNK]), jnp.asarray(y[i:i + EVAL_CHUNK])
        key, sub = jax.random.split(key)
        Z = jnp.clip(x0 + jax.random.uniform(sub, x0.shape, minval=-eps, maxval=eps), -1, 1)
        for _ in range(steps):
            Z = Z + (eps / 4) * jnp.sign(g(Z, yy))
            Z = jnp.clip(jnp.clip(Z, x0 - eps, x0 + eps), -1, 1)
        out.append(np.asarray(f(Z) == yy))
    return np.concatenate(out)


def main():
    model, outdir = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    n_train = int(sys.argv[5]) if len(sys.argv) > 5 else 10000
    data = load(seed, n_train)
    (Xtr, ytr), _, _ = data
    grid = LIP_SCALES if model.startswith("mlp-lip") else TRAIN_EPS
    os.makedirs(outdir, exist_ok=True)
    res = []
    for hyper in grid:
        t0 = time.time()
        P, fwd, marg = train(model, Xtr, ytr, hyper, seed, steps)
        t_train = time.time() - t0
        logit_fn = jax.jit(lambda X: fwd(P, X))
        if model == "rc-ibp":
            L = rc_L(P)
        elif model.startswith("mlp-lip"):
            L = lip_L(P, hyper)
        else:
            L = None
        mj = jax.jit(marg, static_argnums=()) if marg is not None else None

        def cert(X, y, e, logits):
            ok = np.zeros(len(y), bool)
            if mj is not None:
                mm = chunked(lambda Xc, yc: mj(P, Xc, jnp.asarray(yc), e), X, y).copy()
                mm[np.arange(len(y)), y] = np.inf
                ok |= mm.min(1) > 0
            if L is not None:
                ok |= radii(logits, y, L) > e
            return ok

        rec = dict(dataset="mnist", n_train=n_train, steps=steps, seed=seed, model=model,
                   hyper=hyper, params=n_params(P), train_secs=t_train)
        for split, (X, y) in (("val", data[1]), ("test", data[2])):
            logits = chunked(logit_fn, X)
            correct = logits.argmax(1) == y
            rec[f"{split}_clean"] = float(correct.mean())
            certs = {e: cert(X, y, e, logits) & correct for e in EPS}
            rec[f"{split}_cert"] = {str(e): float(certs[e].mean()) for e in EPS}
        X, y = data[2]
        pg = {e: pgd_ok(fwd, P, X, y, e, seed=seed) for e in EPS}
        rec["test_pgd"] = {str(e): float(pg[e].mean()) for e in EPS}
        rec["cert_broken_by_pgd"] = int(sum(np.sum(certs[e] & ~pg[e]) for e in EPS))
        if L is not None:   # gradient check on 500 test points
            J = jax.vmap(jax.jacrev(lambda x: fwd(P, x[None, :])[0]))
            Js = np.concatenate([np.asarray(J(jnp.asarray(X[i:i + 50]))) for i in range(0, 500, 50)])
            rec["max_grad_over_bound"] = float(np.max(np.sum(np.abs(Js), axis=2) / L[None, :]))
            rec["L_max"] = float(np.max(L))
        rec["secs"] = time.time() - t0
        res.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(res, open(os.path.join(outdir, f"mnist_{model}_seed{seed}{TAG}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
