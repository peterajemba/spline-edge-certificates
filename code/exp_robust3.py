"""E7c: interval-bound (IBP-style) training and certification of the
range-closed spline network, on the same data, splits, seeds, radii and
checks as exp_robust2.py.

Interval bounds through a range-closed layer (Remark 2): an edge whose input
lies in [a, b] takes values between the minimum and maximum of the
coefficients whose basis functions can be non-zero on [a, b]; a node's
interval is the convex combination of its edges' intervals. For the last
layer the margin z_y - z_k = sum_i psi_i(h_i) + beta_y - beta_k, where each
psi_i = alpha_y w_yi phi_yi - alpha_k w_ki phi_ki is one spline on the same
basis, so its lower bound is the minimum of its combined coefficients over the
window (this keeps the two outputs' shared dependence on h_i).

A point counts as certified at eps if the interval margin is positive, or if
the Lipschitz radius of Section 7.7 exceeds eps (both are sound).
Usage: python3 -I exp_robust3.py DATASET OUTDIR [steps] [seed]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
import optax
import exp_robust as ER
from splines import n_params, bspline_basis

ds, outdir = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ER.ds, ER.steps = ds, steps
G, p = ER.G, ER.p
h = 2.0 / G
EPS = ER.EPS
TRAIN_EPS = [0.025, 0.05, 0.1, 0.2]
KAPPA_END = [0.5]   # same schedule as the IBP MLP baseline


def window_mask(lo, hi, nb):
    """Boolean (..., nb): coefficient k can be active on [lo, hi]."""
    ma = jnp.clip(jnp.floor((lo - 1e-7 + 1.0) / h), 0, G - 1) + p
    mb = jnp.clip(jnp.floor((hi + 1e-7 + 1.0) / h), 0, G - 1) + p
    k = jnp.arange(nb)
    return (k >= (ma - p)[..., None]) & (k <= mb[..., None])


def _edge_bounds(Cb, m, Bc, r):
    """Interval of each edge on its input interval, as the intersection of two
    sound bounds: the window's coefficient range, and the centre value plus or
    minus the window's slope bound times the half-width (exact as r -> 0).
    Cb: (..., nb) coefficients broadcast to m's shape; Bc: basis at centre."""
    emin = jnp.min(jnp.where(m, Cb, jnp.inf), axis=-1)
    emax = jnp.max(jnp.where(m, Cb, -jnp.inf), axis=-1)
    dm = m[..., 1:] & m[..., :-1]
    slope = jnp.max(jnp.where(dm, jnp.abs(Cb[..., 1:] - Cb[..., :-1]), 0.0), axis=-1) / h
    v = jnp.sum(Bc * Cb, axis=-1)
    return jnp.maximum(emin, v - slope * r), jnp.minimum(emax, v + slope * r)


def rc_ibp_margin(P, X, y, eps):
    """Lower bounds (n, C) on z_y - z_k over the eps-ball within [-1, 1]^d."""
    lo, hi = jnp.clip(X - eps, -1, 1), jnp.clip(X + eps, -1, 1)
    L = len(P["C"])
    for li in range(L - 1):
        C, w = P["C"][li], jax.nn.softmax(P["W"][li], axis=1)       # (o, i, nb), (o, i)
        m = window_mask(lo, hi, C.shape[-1])[:, None, :, :]          # (n, 1, i, nb)
        c, r = (lo + hi) / 2, (hi - lo) / 2
        Bc = bspline_basis(c, G, p)[:, None, :, :]                    # (n, 1, i, nb)
        elo, ehi = _edge_bounds(C[None], m, Bc, r[:, None, :])        # (n, o, i)
        lo, hi = jnp.einsum("noi,oi->no", elo, w), jnp.einsum("noi,oi->no", ehi, w)
        lo, hi = jnp.clip(lo, -1, 1), jnp.clip(hi, -1, 1)
    C, w = P["C"][-1], jax.nn.softmax(P["W"][-1], axis=1)            # (Cls, i, nb)
    A = (P["alpha"][:, None, None] * w[:, :, None]) * C              # alpha_k w_ki c_ki
    D = A[y][:, None] - A[None]                                       # (n, Cls, i, nb)
    m = window_mask(lo, hi, C.shape[-1])[:, None, :, :]
    c, r = (lo + hi) / 2, (hi - lo) / 2
    Bc = bspline_basis(c, G, p)[:, None, :, :]
    dmin = _edge_bounds(D, m, Bc, r[:, None, :])[0].sum(-1)           # (n, Cls)
    bd = P["beta"][y][:, None] - P["beta"][None]
    out = dmin + bd
    return out.at[jnp.arange(len(y)), y].set(0.0)


def train_rc_ibp(Xtr, ytr, eps_t, kappa_end, seed):
    d, Cls = Xtr.shape[1], int(ytr.max()) + 1
    P, fwd, proj, lip, lr = ER.build("rc", d, Cls, jax.random.PRNGKey(seed))
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.01))
    s = opt.init(P)
    X, y = jnp.asarray(Xtr), jnp.asarray(ytr)
    ramp = steps // 2

    def loss(P, t):
        frac = jnp.minimum(1.0, t / ramp)
        e, kappa = eps_t * frac, 1.0 - (1.0 - kappa_end) * frac
        clean = ER.ce(fwd(P, X), y)
        worst = ER.ce(-rc_ibp_margin(P, X, y, e), y)
        return kappa * clean + (1 - kappa) * worst

    @jax.jit
    def step(P, s, t):
        g = jax.grad(loss)(P, t)
        u, s = opt.update(g, s, P)
        return proj(optax.apply_updates(P, u)), s

    for t in range(steps):
        P, s = step(P, s, float(t))
    return P, fwd


def main():
    data = ER.load(seed)
    (Xtr, ytr), _, _ = data
    res = []
    margin = jax.jit(rc_ibp_margin)
    for eps_t in TRAIN_EPS:
        for kend in KAPPA_END:
            t0 = time.time()
            P, fwd = train_rc_ibp(Xtr, ytr, eps_t, kend, seed)
            Lc = ER.certified_L("rc", P)

            def cert_ibp(X, y, e):
                mm = np.array(margin(P, jnp.asarray(X), jnp.asarray(y), e))
                mm[np.arange(len(y)), y] = np.inf
                return mm.min(1) > 0

            def cert_both(X, y, e):
                r = ER.radii(fwd(P, jnp.asarray(X)), y, Lc)
                return cert_ibp(X, y, e) | (r > e)

            rec = dict(dataset=ds, seed=seed, model="rc-ibp", hyper=[eps_t, kend], params=n_params(P))
            for split, (X, y) in (("val", data[1]), ("test", data[2])):
                correct = np.asarray(fwd(P, jnp.asarray(X))).argmax(1) == y
                rec[f"{split}_clean"] = float(correct.mean())
                rec[f"{split}_cert"] = {str(e): float(np.mean(cert_both(X, y, e) & correct)) for e in EPS}
                rec[f"{split}_cert_ibp_only"] = {str(e): float(np.mean(cert_ibp(X, y, e) & correct)) for e in EPS}
            X, y = data[2]
            correct = np.asarray(fwd(P, jnp.asarray(X))).argmax(1) == y
            pg = {e: ER.pgd_acc(fwd, P, X, y, e, seed=seed) for e in EPS}
            rec["test_pgd"] = {str(e): float(pg[e].mean()) for e in EPS}
            rec["cert_broken_by_pgd"] = int(sum(np.sum(cert_both(X, y, e) & correct & ~pg[e]) for e in EPS))
            J = jax.vmap(jax.jacrev(lambda x: fwd(P, x[None, :])[0]))(jnp.asarray(X))
            rec["max_grad_over_bound"] = float(np.max(np.sum(np.abs(np.asarray(J)), axis=2) / Lc[None, :]))
            rec["secs"] = time.time() - t0
            res.append(rec)
            print(json.dumps(rec), flush=True)
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f"robust3_{ds}_seed{seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
