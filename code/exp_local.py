"""E6: interval-propagated certificates, compared with the global bounds of
Theorem 2 and Remark 1 on the same trained networks.
Retrains RC+curv and sigmoid KAN+curv with the penalty weight that the
original run picked on validation (same data, seed and steps), then reports
global and local (K^d cells) bounds and measured values.
Usage: python3 -I exp_local.py TASK OUTDIR [steps] [seeds]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from common import TASKS, make_data, train
from splines import rc_network_bounds, sig_network_bounds, measured_derivatives
from local_bounds import (rc_local_bounds, sig_local_bounds, rc_node_bounds, sig_node_bounds,
                          cell_boxes, cells_for, cell_index)

task, outdir = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
os.environ.setdefault("L9_SIG_LR", "3e-2")
G, p = 10, 3
d = TASKS[task][0]
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
orig = json.load(open(os.path.join(R, "feynman", f"feynman_{task}.json"))) + \
    json.load(open(os.path.join(R, "feynman_sig", f"feynman_{task}_sig.json")))


def lookup(variant, noise, seed):
    for r in orig:
        if r["variant"] == variant and r["noise"] == noise and r["seed"] == seed:
            return r
    raise KeyError((variant, noise, seed))


def per_point(f, X):
    """Per-point l_inf operator norms of gradient and Hessian."""
    signs = jnp.array(np.array(np.meshgrid(*[[-1.0, 1.0]] * d)).reshape(d, -1).T)
    g = jax.vmap(jax.grad(f))(X)
    H = jax.vmap(jax.hessian(f))(X)
    m1 = np.asarray(jnp.sum(jnp.abs(g), axis=1))
    m2 = np.asarray(jnp.max(jnp.einsum("ui,nij,vj->nuv", signs, H, signs), axis=(1, 2)))
    return m1, m2


Kmax = cells_for(d)
Ks = sorted(set([1, 2, 4, Kmax]) & set(range(1, Kmax + 1)))
results = []
for noise in (0.0, 0.05):
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        Xtr, ytr = make_data(task, 1000, rng)
        Xva, yva = make_data(task, 500, rng)
        Xte, yte = make_data(task, 2000, rng)
        mu, sd = ytr.mean(), ytr.std()
        ytr_n = (ytr - mu) / sd + noise * rng.standard_normal(len(ytr))
        yte_c = (yte - mu) / sd
        Xu = np.random.default_rng(7000 + seed).uniform(-1, 1, size=(2000, d))
        for variant in ("rc+curv", "sig+curv"):
            kind = variant.split("+")[0]
            o = lookup(variant, noise, seed)
            t0 = time.time()
            P, fwd, hid = train(kind, Xtr, ytr_n, G, p, lam=o["lam"], steps=steps, seed=seed)
            te = float(jnp.sqrt(jnp.mean((fwd(P, jnp.asarray(Xte)) - yte_c) ** 2)))
            f1 = lambda x: fwd(P, x[None, :])[0]
            Xm = jnp.asarray(np.concatenate([Xte[:300], Xu]))
            meas = measured_derivatives(f1, Xm, order3=(d <= 4))
            glob = rc_network_bounds(P, G, p) if kind == "rc" else sig_network_bounds(P, G, p)
            Pn = jax.tree_util.tree_map(np.asarray, P)
            fn = rc_local_bounds if kind == "rc" else sig_local_bounds
            fnode = rc_node_bounds if kind == "rc" else sig_node_bounds
            loc, node = {}, {}
            for K in Ks:
                M = fn(Pn, G, p, cell_boxes(d, K))
                loc[K] = [float(np.max(m)) for m in M]
                M = fnode(Pn, G, p, cell_boxes(d, K))
                node[K] = [float(np.max(m)) for m in M]
            node_noprop = [float(np.max(m)) for m in fnode(Pn, G, p, cell_boxes(d, 1), propagate=False)]
            # per-cell check at the finest split: every point's measured norm
            # must sit below its own cell's node-wise bound
            Mk = fnode(Pn, G, p, cell_boxes(d, Kmax))
            m1p, m2p = per_point(f1, Xm)
            ci = cell_index(np.asarray(Xm), Kmax)
            viol1 = int(np.sum(m1p > Mk[0][ci] * (1 + 1e-5)))
            viol2 = int(np.sum(m2p > Mk[1][ci] * (1 + 1e-5)))
            rec = dict(task=task, d=d, noise=noise, seed=seed, variant=variant, lam=o["lam"],
                       test_rmse=te, test_rmse_orig=o["test_rmse"],
                       meas_M1=meas[0], meas_M2=meas[1], meas_M3=meas[2],
                       global_M=list(glob), local_M={str(k): v for k, v in loc.items()},
                       node_noprop_M=node_noprop, node_M={str(k): v for k, v in node.items()},
                       Kmax=Kmax, cells=Kmax ** d, cell_viol_M1=viol1, cell_viol_M2=viol2,
                       secs=time.time() - t0)
            results.append(rec)
            print(json.dumps(rec), flush=True)
os.makedirs(outdir, exist_ok=True)
json.dump(results, open(os.path.join(outdir, f"local_{task}.json"), "w"), indent=1)
