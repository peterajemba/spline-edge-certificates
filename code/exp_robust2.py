"""E7b: certified robustness with stronger baselines and a finer penalty grid.
Same datasets, splits, seeds, radii and checks as exp_robust.py. Every
hyperparameter value is trained once; analyze_robust2.py then picks, for each
model family and each radius, the value with the best validation certified
accuracy at that radius (the same rule for every family).

Families
  rc+cert    range-closed spline network, node-wise certificate as penalty (mu grid)
  sig+cert   sigmoid-wrapped KAN, node-wise certificate as penalty (mu grid)
  mlp+cert   SiLU MLP, product of l_inf operator norms as penalty (mu grid)
  mlp-ibp    ReLU MLP trained and certified by interval bound propagation
             (Gowal et al., 2018 [UNCHECKED]); train radius grid
  mlp-lip    l_inf 1-Lipschitz MLP: weights normalized to column l1 norm <= 1,
             MaxMin activations (Anil et al., 2019 [UNCHECKED]); output scale grid
Usage: python3 -I exp_robust2.py DATASET OUTDIR [steps] [seed]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
import optax
import exp_robust as ER
from splines import n_params

ds, outdir = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ER.ds, ER.steps = ds, steps
EPS = ER.EPS
MUS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
IBP_EPS = [0.025, 0.05, 0.1, 0.2]
LIP_SCALES = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]


# ----------------------------------------------------------------- IBP MLP (ReLU)
def init_relu_mlp(key, widths):
    return ER.init_mlp(key, widths)


def relu_fwd(P, X):
    h = X
    for W, b in P[:-1]:
        h = jax.nn.relu(h @ W + b)
    W, b = P[-1]
    return h @ W + b


def ibp_margin_lower(P, X, y, eps):
    """Lower bounds on z_y - z_k over the l_inf ball of radius eps intersected
    with [-1, 1]^d; entry y is 0. Shape (n, C)."""
    lo, hi = jnp.clip(X - eps, -1, 1), jnp.clip(X + eps, -1, 1)
    for W, b in P[:-1]:
        c, r = (lo + hi) / 2, (hi - lo) / 2
        c2, r2 = c @ W + b, r @ jnp.abs(W)
        lo, hi = jax.nn.relu(c2 - r2), jax.nn.relu(c2 + r2)
    W, b = P[-1]
    c, r = (lo + hi) / 2, (hi - lo) / 2
    Wd = W.T[y][:, :, None] - W[None]                 # (n, h, C): w_y - w_k
    bd = b[y][:, None] - b[None]                      # (n, C)
    return jnp.einsum("nh,nhc->nc", c, Wd) + bd - jnp.einsum("nh,nhc->nc", r, jnp.abs(Wd))


def train_ibp(Xtr, ytr, eps_t, seed):
    d, C = Xtr.shape[1], int(ytr.max()) + 1
    P = init_relu_mlp(jax.random.PRNGKey(seed), [d, 64, 64, C])
    opt = optax.adam(optax.cosine_decay_schedule(3e-3, steps, alpha=0.01))
    s = opt.init(P)
    X, y = jnp.asarray(Xtr), jnp.asarray(ytr)
    ramp = steps // 2

    def loss(P, t):
        frac = jnp.minimum(1.0, t / ramp)
        e, kappa = eps_t * frac, 1.0 - 0.5 * frac       # standard schedule
        clean = ER.ce(relu_fwd(P, X), y)
        worst = ER.ce(-ibp_margin_lower(P, X, y, e), y)
        return kappa * clean + (1 - kappa) * worst

    @jax.jit
    def step(P, s, t):
        g = jax.grad(loss)(P, t)
        u, s = opt.update(g, s, P)
        return optax.apply_updates(P, u), s

    for t in range(steps):
        P, s = step(P, s, float(t))
    return P


def ibp_certified(P, X, y, eps):
    m = np.array(ibp_margin_lower(P, jnp.asarray(X), jnp.asarray(y), eps))
    m[np.arange(len(y)), y] = np.inf
    return m.min(axis=1) > 0


# ----------------------------------------------------------------- l_inf Lipschitz MLP
def lip_norm(W):
    # x -> x W has l_inf operator norm max_j sum_i |W_ij|; scale each column to <= 1
    return W / jnp.maximum(1.0, jnp.sum(jnp.abs(W), axis=0, keepdims=True))


def maxmin(h):
    a, b = h[..., 0::2], h[..., 1::2]
    return jnp.concatenate([jnp.maximum(a, b), jnp.minimum(a, b)], axis=-1)


def lip_fwd(P, X, scale):
    h = X
    for W, b in P[:-1]:
        h = maxmin(h @ lip_norm(W) + b)
    W, b = P[-1]
    return scale * (h @ lip_norm(W) + b)


def lip_L(P, scale):
    """Per-output certified Lipschitz bounds: MaxMin is 1-Lipschitz in l_inf."""
    s = 1.0
    for W, b in P[:-1]:
        s *= float(jnp.max(jnp.sum(jnp.abs(lip_norm(W)), axis=0)))
    W, b = P[-1]
    return scale * s * np.asarray(jnp.sum(jnp.abs(lip_norm(W)), axis=0), dtype=np.float64)


def train_lip(Xtr, ytr, scale, seed):
    d, C = Xtr.shape[1], int(ytr.max()) + 1
    P = ER.init_mlp(jax.random.PRNGKey(seed), [d, 64, 64, C])
    opt = optax.adam(optax.cosine_decay_schedule(3e-3, steps, alpha=0.01))
    s = opt.init(P)
    X, y = jnp.asarray(Xtr), jnp.asarray(ytr)

    @jax.jit
    def step(P, s):
        g = jax.grad(lambda P: ER.ce(lip_fwd(P, X, scale), y))(P)
        u, s = opt.update(g, s, P)
        return optax.apply_updates(P, u), s

    for _ in range(steps):
        P, s = step(P, s)
    return P


# ----------------------------------------------------------------- evaluation
def evaluate(name, hyper, fwd, P, data, cert_fn, L=None):
    """cert_fn(X, y, eps) -> bool array of certified points."""
    out = dict(dataset=ds, seed=seed, model=name, hyper=hyper, params=n_params(P))
    for split, (X, y) in (("val", data[1]), ("test", data[2])):
        logits = np.asarray(fwd(P, jnp.asarray(X)))
        correct = logits.argmax(1) == y
        out[f"{split}_clean"] = float(correct.mean())
        out[f"{split}_cert"] = {str(e): float(np.mean(cert_fn(X, y, e) & correct)) for e in EPS}
    X, y = data[2]
    logits = np.asarray(fwd(P, jnp.asarray(X)))
    correct = logits.argmax(1) == y
    pg = {e: ER.pgd_acc(fwd, P, X, y, e, seed=seed) for e in EPS}
    out["test_pgd"] = {str(e): float(pg[e].mean()) for e in EPS}
    out["cert_broken_by_pgd"] = int(sum(np.sum(cert_fn(X, y, e) & correct & ~pg[e]) for e in EPS))
    if L is not None:
        J = jax.vmap(jax.jacrev(lambda x: fwd(P, x[None, :])[0]))(jnp.asarray(X))
        out["max_grad_over_bound"] = float(np.max(np.sum(np.abs(np.asarray(J)), axis=2) / L[None, :]))
        out["L_max"] = float(np.max(L))
    return out


def lip_cert_fn(fwd, P, L):
    def f(X, y, eps):
        r = ER.radii(fwd(P, jnp.asarray(X)), y, L)
        return r > eps
    return f


data = ER.load(seed)
(Xtr, ytr), _, _ = data
res = []


def emit(rec, t0):
    rec["secs"] = time.time() - t0
    res.append(rec)
    print(json.dumps(rec), flush=True)


for kind in (() if os.environ.get("L9_SKIP_SPLINE") else ("rc", "sig", "mlp")):
    for mu in MUS:
        t0 = time.time()
        P, fwd = ER.train(kind, Xtr, ytr, mu, 0.0, seed)
        L = ER.certified_L(kind, P)
        emit(evaluate(kind + "+cert", mu, fwd, P, data, lip_cert_fn(fwd, P, L), L), t0)
for eps_t in IBP_EPS:
    t0 = time.time()
    P = train_ibp(Xtr, ytr, eps_t, seed)
    emit(evaluate("mlp-ibp", eps_t, relu_fwd, P, data, lambda X, y, e: ibp_certified(P, X, y, e)), t0)
for sc in LIP_SCALES:
    t0 = time.time()
    P = train_lip(Xtr, ytr, sc, seed)
    fwd = lambda P_, X, sc=sc: lip_fwd(P_, X, sc)
    L = lip_L(P, sc)
    emit(evaluate("mlp-lip", sc, fwd, P, data, lip_cert_fn(fwd, P, L), L), t0)
os.makedirs(outdir, exist_ok=True)
json.dump(res, open(os.path.join(outdir, f"robust2_{ds}_seed{seed}.json"), "w"), indent=1)
