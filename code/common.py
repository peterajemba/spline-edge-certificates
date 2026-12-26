"""Training helpers and benchmark functions for line 9."""
import math
import numpy as np
import jax
import jax.numpy as jnp
import optax
import scipy.special as sps
from splines import (init_sig, lsuv_sig, sig_forward, sig_hidden, init_rc, rc_forward, rc_hidden, project_rc, init_kan, kan_forward,
                     kan_hidden, init_mlp, mlp_forward, curvature_penalty)

# Feynman-style equations (formulas as listed in the AI Feynman database,
# Udrescu and Tegmark 2020; input ranges chosen here, not claimed to match).
TASKS = {
    "I.6.2a":  (1, [(1, 3)], lambda v: np.exp(-v[0] ** 2 / 2) / np.sqrt(2 * np.pi)),
    "I.6.2":   (2, [(1, 3)] * 2, lambda v: np.exp(-(v[0] / v[1]) ** 2 / 2) / (np.sqrt(2 * np.pi) * v[1])),
    "I.12.11": (5, [(1, 5)] * 5, lambda v: v[0] * (v[1] + v[2] * v[3] * np.sin(v[4]))),
    "I.27.6":  (3, [(1, 5)] * 3, lambda v: 1 / (1 / v[0] + v[2] / v[1])),
    "I.37.4":  (3, [(1, 5)] * 3, lambda v: v[0] + v[1] + 2 * np.sqrt(v[0] * v[1]) * np.cos(v[2])),
    "I.47.23": (3, [(1, 5)] * 3, lambda v: np.sqrt(v[0] * v[1] / v[2])),
    "I.10.7":  (3, [(1, 5), (1, 2), (3, 10)], lambda v: v[0] / np.sqrt(1 - v[1] ** 2 / v[2] ** 2)),
    "I.50.26": (4, [(1, 3)] * 4, lambda v: v[0] * (np.cos(v[1] * v[2]) + v[3] * np.cos(v[1] * v[2]) ** 2)),
    # toy functions from Liu et al. (2024), on [-1, 1]^d
    "toy_expsin": (2, [(-1, 1)] * 2, lambda v: np.exp(np.sin(np.pi * v[0]) + v[1] ** 2)),
    "toy_xy":     (2, [(-1, 1)] * 2, lambda v: v[0] * v[1]),
    "toy_4d":     (4, [(-1, 1)] * 4, lambda v: np.exp(0.5 * (np.sin(np.pi * (v[0] ** 2 + v[1] ** 2)) + np.sin(np.pi * (v[2] ** 2 + v[3] ** 2))))),
    "toy_bessel": (1, [(-1, 1)], lambda v: sps.j0(20 * v[0])),
}


def make_data(name, n, rng):
    d, ranges, f = TASKS[name]
    lo = np.array([r[0] for r in ranges]); hi = np.array([r[1] for r in ranges])
    U = rng.uniform(-1, 1, size=(n, d))
    V = lo + (U + 1) / 2 * (hi - lo)
    y = f(V.T)
    return U, y


def build(kind, key, d, G, p, width=8, depth=2):
    widths = [d] + [width] * depth + [1]
    if kind == "rc":
        params = init_rc(key, widths, G, p)
        fwd = lambda P, X: rc_forward(P, X, G, p)[:, 0]
        proj = project_rc
        Cs = lambda P: P["C"]
        hid = lambda P, X: rc_hidden(P, X, G, p)[:-1]
    elif kind == "sig":
        params = init_sig(key, widths, G, p)
        fwd = lambda P, X: sig_forward(P, X, G, p)[:, 0]
        proj = lambda P: P
        Cs = lambda P: P["C"]
        hid = lambda P, X: sig_hidden(P, X, G, p)[:-1]
    elif kind == "kan":
        params = init_kan(key, widths, G, p)
        fwd = lambda P, X: kan_forward(P, X, G, p)[:, 0]
        proj = lambda P: P
        Cs = lambda P: P["C"]
        hid = lambda P, X: kan_hidden(P, X, G, p)[:-1]
    else:
        params = init_mlp(key, [d, 64, 64, 1])
        fwd = lambda P, X: mlp_forward(P, X)[:, 0]
        proj = lambda P: P
        Cs = lambda P: []
        hid = lambda P, X: []
    return params, fwd, proj, Cs, hid


def train(kind, Xtr, ytr, G=10, p=3, lam=0.0, steps=3000, seed=0, lr=None, width=8, depth=2):
    d = Xtr.shape[1]
    key = jax.random.PRNGKey(seed)
    params, fwd, proj, Cs, hid = build(kind, key, d, G, p, width, depth)
    if kind == "sig":
        params = lsuv_sig(params, jnp.asarray(Xtr), G, p)
    if lr is None:
        # chosen on validation error of three pilot tasks (toy_xy, I.6.2, toy_expsin)
        lr = {"mlp": 1e-2, "kan": 1e-2, "rc": 1e-1, "sig": float(__import__("os").environ.get("L9_SIG_LR", "1e-2"))}[kind]
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.01)
    opt = optax.adam(sched)
    state = opt.init(params)
    Xtr = jnp.asarray(Xtr); ytr = jnp.asarray(ytr)

    def loss(P):
        r = fwd(P, Xtr) - ytr
        L = jnp.mean(r ** 2)
        if lam > 0:
            L = L + lam * curvature_penalty(Cs(P), G)
        return L

    @jax.jit
    def step(P, s):
        L, g = jax.value_and_grad(loss)(P)
        u, s = opt.update(g, s, P)
        P = optax.apply_updates(P, u)
        return proj(P), s, L

    for _ in range(steps):
        params, state, L = step(params, state)
    return params, fwd, hid


def out_of_grid_fraction(hid, params, X):
    hs = hid(params, jnp.asarray(X))
    if not hs:
        return None
    tot = sum(int(np.prod(h.shape)) for h in hs)
    out = sum(int(jnp.sum(jnp.abs(h) > 1.0)) for h in hs)
    return out / tot
