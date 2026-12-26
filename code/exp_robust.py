"""E7: using the certificate. Certified l_inf robustness on two public
classification datasets bundled with scikit-learn (no download):
  digits         UCI optical digits, 8x8 images, 64 inputs, 10 classes
  breast_cancer  Wisconsin diagnostic, 30 inputs, 2 classes
Inputs are mapped to [-1, 1]. A perturbation must keep the input in [-1, 1]^d
(the domain the certificate covers). For a test point with true class y,
the certified radius is r = min_k (f_y - f_k) / (L_y + L_k), where L_k bounds
||grad f_k||_1 on [-1, 1]^d, so no input within l_inf distance r changes the
prediction. Certified accuracy at eps = share of test points that are correct
with r > eps (a lower bound on robust accuracy); PGD accuracy is an upper bound.

Models: RC (range-closed, node-wise certificate, Theorem 2b), sigmoid-wrapped
KAN (node-wise with intervals), MLP (product of l_inf operator norms, the
standard global Lipschitz bound). '+cert' adds mu * (certified Lipschitz bound)
to the training loss; mu is chosen on validation certified accuracy at
eps = 0.1. Usage: python3 -I exp_robust.py DATASET OUTDIR [steps] [seeds]"""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
import optax
from sklearn.datasets import load_digits, load_breast_cancer
from splines import (init_rc, rc_forward, project_rc, init_sig, lsuv_sig, sig_forward,
                     init_mlp, mlp_forward, curvature_penalty, n_params)
from local_bounds import rc_node_bounds, sig_node_bounds, cell_boxes

if __name__ == "__main__":
    ds, outdir = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
else:   # imported by exp_robust2: set ds and steps there
    ds, outdir, steps, seeds = "digits", None, 2000, 3
G, p = 10, 3
EPS = [0.025, 0.05, 0.1, 0.2]
MUS = [1e-3, 1e-2, 1e-1]
SILU_LIP = 1.0998  # max |silu'| (attained near x = 2.4)


def load(seed):
    if ds == "digits":
        X, y = load_digits(return_X_y=True)
        X = X / 8.0 - 1.0                      # pixel 0..16 -> [-1, 1]
        sizes = (1000, 300)
    else:
        X, y = load_breast_cancer(return_X_y=True)
        sizes = (340, 100)
    rng = np.random.default_rng(3000 + seed)
    idx = rng.permutation(len(y))
    tr, va, te = idx[:sizes[0]], idx[sizes[0]:sizes[0] + sizes[1]], idx[sizes[0] + sizes[1]:]
    if ds != "digits":                         # min-max from the training split
        lo, hi = X[tr].min(0), X[tr].max(0)
        X = np.clip(2 * (X - lo) / (hi - lo + 1e-12) - 1, -1, 1)
    return [(X[s].astype(np.float32), y[s]) for s in (tr, va, te)]


def ce(logits, y):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], 1))


# certified Lipschitz bounds per output (differentiable versions for training)
def rc_lip(P):
    h = 2.0 / G
    g = jnp.ones(P["C"][0].shape[1])
    for C, W in zip(P["C"], P["W"]):
        e1 = jnp.max(jnp.abs(C[..., 1:] - C[..., :-1]), axis=-1) / h
        g = (jax.nn.softmax(W, axis=1) * e1) @ g
    return jnp.abs(P["alpha"]) * g


def sig_lip(P):
    h = 2.0 / G
    g = jnp.ones(P["C"][0].shape[1])
    L = len(P["C"])
    for li, C in enumerate(P["C"]):
        e1 = jnp.max(jnp.abs(C[..., 1:] - C[..., :-1]), axis=-1) / h
        g = e1 @ g
        if li < L - 1:
            g = 0.5 * g                       # sup |d/dz (2 sigma(z) - 1)|
    return g


def mlp_lip(P):
    # x -> x W: l_inf operator norm = max_j sum_i |W_ij|; last layer per output
    s = 1.0
    for W, b in P[:-1]:
        s = s * jnp.max(jnp.sum(jnp.abs(W), axis=0)) * SILU_LIP
    W, b = P[-1]
    return s * jnp.sum(jnp.abs(W), axis=0)


def build(kind, d, C, key):
    if kind == "rc":
        P = init_rc(key, [d, 16, 16, C], G, p)
        P["alpha"] = 4.0 * P["alpha"]
        return P, (lambda P, X: rc_forward(P, X, G, p)), project_rc, rc_lip, 1e-1
    if kind == "sig":
        P = init_sig(key, [d, 16, 16, C], G, p)
        return P, (lambda P, X: sig_forward(P, X, G, p)), (lambda P: P), sig_lip, 3e-2
    P = init_mlp(key, [d, 64, 64, C])
    return P, (lambda P, X: mlp_forward(P, X)), (lambda P: P), mlp_lip, 3e-3


def train(kind, Xtr, ytr, mu, lam, seed):
    d, C = Xtr.shape[1], int(ytr.max()) + 1
    P, fwd, proj, lip, lr = build(kind, d, C, jax.random.PRNGKey(seed))
    if kind == "sig":
        P = lsuv_sig(P, jnp.asarray(Xtr), G, p)
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.01))
    s = opt.init(P)
    X, y = jnp.asarray(Xtr), jnp.asarray(ytr)

    def loss(P):
        L = ce(fwd(P, X), y)
        if mu > 0:
            L = L + mu * jnp.max(lip(P))
        if lam > 0:
            L = L + lam * curvature_penalty(P["C"], G)
        return L

    @jax.jit
    def step(P, s):
        g = jax.grad(loss)(P)
        u, s = opt.update(g, s, P)
        return proj(optax.apply_updates(P, u)), s

    for _ in range(steps):
        P, s = step(P, s)
    return P, fwd


def certified_L(kind, P):
    """Sound per-output Lipschitz bounds (l_inf in, |.| out) on [-1, 1]^d."""
    Pn = jax.tree_util.tree_map(lambda a: np.asarray(a, dtype=np.float64), P)
    d = (Pn["C"][0].shape[1] if kind != "mlp" else Pn[0][0].shape[0])
    if kind == "rc":
        return rc_node_bounds(Pn, G, p, cell_boxes(d, 1), reduce=False)[0][0]
    if kind == "sig":
        return sig_node_bounds(Pn, G, p, cell_boxes(d, 1), reduce=False)[0][0]
    return np.asarray(mlp_lip(Pn), dtype=np.float64)


def radii(logits, y, L):
    logits = np.asarray(logits, dtype=np.float64)
    n, C = logits.shape
    fy = logits[np.arange(n), y]
    r = np.full(n, np.inf)
    for k in range(C):
        rk = (fy - logits[:, k]) / (L[y] + L[k])
        r = np.where(k == y, r, np.minimum(r, rk))
    correct = logits.argmax(1) == y
    return np.where(correct, r, -1.0)


def pgd_acc(fwd, P, X, y, eps, steps=20, seed=0):
    X, y = jnp.asarray(X), jnp.asarray(y)
    g = jax.jit(jax.grad(lambda Z: ce(fwd(P, Z), y) * len(y)))
    key = jax.random.PRNGKey(seed)
    Z = jnp.clip(X + jax.random.uniform(key, X.shape, minval=-eps, maxval=eps), -1, 1)
    for _ in range(steps):
        Z = Z + (eps / 4) * jnp.sign(g(Z))
        Z = jnp.clip(jnp.clip(Z, X - eps, X + eps), -1, 1)
    return np.asarray(jnp.argmax(fwd(P, Z), 1) == y)


if __name__ == "__main__":
    VARIANTS = [("mlp", 0, 0), ("mlp+cert", None, 0), ("rc", 0, 0), ("rc+curv", 0, 1e-6),
                ("rc+cert", None, 0), ("sig", 0, 0), ("sig+cert", None, 0)]
    res = []
    for seed in range(seeds):
        (Xtr, ytr), (Xva, yva), (Xte, yte) = load(seed)
        for name, mu, lam in VARIANTS:
            kind = name.split("+")[0]
            t0 = time.time()
            best = None
            for m in (MUS if mu is None else [mu]):
                P, fwd = train(kind, Xtr, ytr, m, lam, seed)
                L = certified_L(kind, P)
                rv = radii(fwd(P, jnp.asarray(Xva)), yva, L)
                score = float(np.mean(rv > 0.1)) if mu is None else 0.0
                if best is None or score > best[0]:
                    best = (score, m, P, L)
            _, m, P, L = best
            lt = fwd(P, jnp.asarray(Xte))
            r = radii(lt, yte, L)
            pg = {e: pgd_acc(fwd, P, Xte, yte, e, seed=seed) for e in EPS}
            viol = int(sum(np.sum((r > e) & ~pg[e]) for e in EPS))   # certified but broken
            J = jax.vmap(jax.jacrev(lambda x: fwd(P, x[None, :])[0]))(jnp.asarray(Xte))  # (n, C, d)
            grad_ratio = float(np.max(np.sum(np.abs(np.asarray(J)), axis=2) / L[None, :]))
            rec = dict(dataset=ds, seed=seed, model=name, mu=m, lam=lam, params=n_params(P),
                       clean_acc=float(np.mean(r >= 0)), median_radius=float(np.median(np.maximum(r, 0))),
                       L_max=float(np.max(L)),
                       cert_acc={str(e): float(np.mean(r > e)) for e in EPS},
                       pgd_acc={str(e): float(pg[e].mean()) for e in EPS},
                       cert_broken_by_pgd=viol, max_grad_over_bound=grad_ratio,
                       secs=time.time() - t0)
            res.append(rec)
            print(json.dumps(rec), flush=True)
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(os.path.join(outdir, f"robust_{ds}.json"), "w"), indent=1)
