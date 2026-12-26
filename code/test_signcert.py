"""Soundness checks for signcert.py: (1) span hulls contain phi^(q) on a dense
grid; (2) on random networks of both kinds, the true l1 gradient norm and
l_inf Hessian norm at random points never exceed the bound of a box that holds
the point."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("L9_X64", "1")
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from splines import bspline_basis, measured_derivatives
import signcert as sc

rng = np.random.default_rng(0)
bad = 0
for p in (2, 3):
    for G in (3, 6, 10, 12):
        C = rng.standard_normal((3, 2, G + p))
        xs = np.linspace(-1, 1, 20001)[:-1]
        f = lambda t: jnp.einsum("nib,oib->noi", bspline_basis(t, G, p), jnp.asarray(C))
        T = jnp.asarray(np.tile(xs[:, None], (1, 2)))
        one = jnp.ones_like(T)
        vals = [f(T), jax.jvp(f, (T,), (one,))[1], jax.jvp(lambda t: jax.jvp(f, (t,), (one,))[1], (T,), (one,))[1]]
        span = np.clip(np.floor((xs + 1) / (2 / G)).astype(int), 0, G - 1)
        for q in (0, 1, 2):
            lo, hi = sc.window_hulls(C, G, p, q)
            v = np.array(vals[q])                       # (N, o, i)
            L = lo[..., span].transpose(2, 0, 1); H = hi[..., span].transpose(2, 0, 1)
            tol = 1e-6 * (1 + np.abs(v))
            if q == p:  # phi^(p) jumps at knots, so its value there belongs to either span
                at_knot = np.abs((xs + 1) / (2 / G) - np.round((xs + 1) / (2 / G))) < 1e-9
                ok = ~at_knot[:, None, None]
            else:
                ok = np.ones_like(v, dtype=bool)
            bad += int(np.sum(((v < L - tol) | (v > H + tol)) & ok))
print("hull violations:", bad)

def rand_net(kind, d, depth, G, p):
    widths = [d] + [8] * depth + [1]
    Cs, ws = [], []
    for i in range(len(widths) - 1):
        if kind == "rc":
            C = np.clip(rng.uniform(-1, 1, (widths[i + 1], widths[i], G + p)), -1, 1)
            W = rng.standard_normal((widths[i + 1], widths[i]))
            w = np.exp(W) / np.exp(W).sum(1, keepdims=True)
        else:
            C = rng.standard_normal((widths[i + 1], widths[i], G + p)) * 0.6
            w = np.ones((widths[i + 1], widths[i]))
        Cs.append(C); ws.append(w)
    return Cs, ws

def fwd_factory(kind, Cs, ws, G, p):
    def f(x):
        h = x
        for li, (C, w) in enumerate(zip(Cs, ws)):
            z = jnp.einsum("ib,oib,oi->o", bspline_basis(h, G, p), jnp.asarray(C), jnp.asarray(w))
            h = z if (kind == "rc" or li == len(Cs) - 1) else 2 * jax.nn.sigmoid(z) - 1
        return h[0]
    return f

viol = 0; ratios = []
for kind, p in (("rc", 3), ("sw", 2)):
    for d in (2, 3, 4):
        for depth in (2, 3):
            G = 10 if kind == "rc" else 12
            Cs, ws = rand_net(kind, d, depth, G, p)
            net = sc.Net(Cs, ws, G, p, sig=(kind == "sw"))
            f = fwd_factory(kind, Cs, ws, G, p)
            for _ in range(20):
                c = rng.uniform(-1, 1, d); r = rng.uniform(0.01, 0.4, d)
                a = np.clip(c - r, -1, 1); b = np.clip(c + r, -1, 1)
                m1b, m2b = net.box_bounds(a[None], b[None])
                X = rng.uniform(a, b, (50, d))
                m1, m2, _ = measured_derivatives(f, jnp.asarray(X), order3=False)
                viol += int(m1 > m1b[0] * (1 + 1e-9)) + int(m2 > m2b[0] * (1 + 1e-9))
                ratios.append((m1b[0] / max(m1, 1e-12), m2b[0] / max(m2, 1e-12)))
print("box violations:", viol, "of", 2 * len(ratios), "; median bound/measured within boxes:", np.median(np.array(ratios), 0))

# RecurJac-style backward recursion: soundness on the same random boxes
viol = 0; rr = []
for kind, p in (("rc", 3), ("sw", 2)):
    for d in (2, 3, 4):
        for depth in (2, 3):
            G = 10 if kind == "rc" else 12
            Cs, ws = rand_net(kind, d, depth, G, p)
            net = sc.Net(Cs, ws, G, p, sig=(kind == "sw"))
            f = fwd_factory(kind, Cs, ws, G, p)
            for _ in range(20):
                c = rng.uniform(-1, 1, d); r = rng.uniform(0.01, 0.4, d)
                a = np.clip(c - r, -1, 1); b = np.clip(c + r, -1, 1)
                bb = net.jac_backward(a[None], b[None])[0]
                fb = net.box_bounds(a[None], b[None], second=False)[0][0]
                X = rng.uniform(a, b, (50, d))
                m1, _, _ = measured_derivatives(f, jnp.asarray(X), order3=False)
                viol += int(m1 > bb * (1 + 1e-9)); rr.append(bb / fb)
print("backward violations:", viol, "of", len(rr), "; median backward/forward:", np.median(rr))
