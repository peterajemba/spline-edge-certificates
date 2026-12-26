"""Soundness check for the MNIST interval bounds of the range-closed network:
for a briefly trained network and 200 test images, sample 200 random points
(corners and interior) in each eps-ball within [-1, 1]^784 and confirm that
every sampled margin z_y - z_k is at or above the interval lower bound.
Usage: python3 -I check_mnist_bounds.py OUTFILE"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
import exp_mnist as M

(Xtr, ytr), _, (Xte, yte) = M.load(0, 10000)
out = {}
for hyper in (0.1, 0.4):
    P, fwd, marg = M.train("rc-ibp", Xtr, ytr, hyper, 0, 600)
    X, y = jnp.asarray(Xte[:200]), jnp.asarray(yte[:200])
    for eps in M.EPS:
        lb = np.asarray(jax.jit(marg)(P, X, y, eps))
        worst_gap, key = np.inf, jax.random.PRNGKey(1)
        for t in range(200):
            key, k1, k2 = jax.random.split(key, 3)
            u = jax.random.uniform(k1, X.shape, minval=-1, maxval=1)
            if t % 2 == 0:
                u = jnp.sign(u)            # corners of the box
            Z = jnp.clip(X + eps * u, -1, 1)
            z = np.asarray(fwd(P, Z))
            m = z[np.arange(len(y)), np.asarray(y)][:, None] - z
            gap = m - lb
            gap[np.arange(len(y)), np.asarray(y)] = np.inf
            worst_gap = min(worst_gap, float(gap.min()))
        out[f"train{hyper}_eps{eps}"] = worst_gap
        print(hyper, eps, worst_gap, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("violations (gap < -1e-5):", sum(v < -1e-5 for v in out.values()))
