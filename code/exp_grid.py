"""E4: grid sweep. How the certified derivative bounds and the Zhang-Zhou
complexity measure change as the grid is refined, for range-closed networks
with and without the curvature penalty.
Usage: python3 -I exp_grid.py TASK OUTDIR [steps] [seeds]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax.numpy as jnp
from common import make_data, train
from splines import rc_network_bounds, sig_network_bounds, zhang_zhou_measure, zhang_zhou_exact, measured_derivatives

task, outdir = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
KIND = sys.argv[5] if len(sys.argv) > 5 else "rc"
p = 3
res = []
for seed in range(seeds):
    rng = np.random.default_rng(2000 + seed)
    Xtr, ytr = make_data(task, 1000, rng); Xte, yte = make_data(task, 2000, rng)
    mu, sd = ytr.mean(), ytr.std()
    ytr_n = (ytr - mu) / sd + 0.05 * rng.standard_normal(len(ytr)); yte_c = (yte - mu) / sd
    for G in (5, 10, 20, 40):
        for lam in (0.0, 1e-6):
            P, fwd, hid = train(KIND, Xtr, ytr_n, G, p, lam=lam, steps=steps, seed=seed)
            tr = float(jnp.mean((fwd(P, jnp.asarray(Xtr)) - ytr_n) ** 2))
            te = float(jnp.mean((fwd(P, jnp.asarray(Xte)) - yte_c) ** 2)) + 0.05 ** 2  # noisy-test equivalent
            b = rc_network_bounds(P, G, p) if KIND == "rc" else sig_network_bounds(P, G, p)
            m = measured_derivatives(lambda x: fwd(P, x[None, :])[0], jnp.asarray(Xte[:300]), order3=True)
            rec = dict(task=task, seed=seed, G=G, lam=lam, train_mse=tr, test_mse_plus_noise=te,
                       gap=te - tr, test_rmse_clean=float(np.sqrt(te - 0.05 ** 2)),
                       bound_M1=b[0], bound_M2=b[1], bound_M3=b[2],
                       meas_M1=m[0], meas_M2=m[1], meas_M3=m[2], zz=zhang_zhou_measure(P, G, p) if KIND == "rc" else None,
                       zz_exact=zhang_zhou_exact(P, G, p, Xtr.shape[1]) if KIND == "rc" else None, kind=KIND)
            res.append(rec); print(json.dumps(rec), flush=True)
os.makedirs(outdir, exist_ok=True)
json.dump(res, open(os.path.join(outdir, f"grid_{task}{'' if KIND == 'rc' else '_' + KIND}.json"), "w"), indent=1)
