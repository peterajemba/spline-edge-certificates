"""E2: function fitting on Feynman-style equations and KAN toy functions.
Usage: python3 -I exp_feynman.py TASK OUTDIR [steps] [seeds]
Noise is added to training and validation targets only; test error is
measured against the noiseless function (function recovery)."""
import sys, json, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from common import TASKS, make_data, train, out_of_grid_fraction
from splines import rc_network_bounds, sig_network_bounds, measured_derivatives, n_params

task, outdir = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
VARIANTS = sys.argv[5].split(",") if len(sys.argv) > 5 else ["mlp", "kan", "kan+curv", "rc", "rc+curv"]
SUFFIX = sys.argv[6] if len(sys.argv) > 6 else ""
G, p = 10, 3
LAMS = [1e-6, 1e-4]
d = TASKS[task][0]
results = []
for noise in (0.0, 0.05):
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        Xtr, ytr = make_data(task, 1000, rng)
        Xva, yva = make_data(task, 500, rng)
        Xte, yte = make_data(task, 2000, rng)
        mu, sd = ytr.mean(), ytr.std()
        z = lambda y: (y - mu) / sd
        ytr_n = z(ytr) + noise * rng.standard_normal(len(ytr))
        yva_n = z(yva) + noise * rng.standard_normal(len(yva))
        yte_c = z(yte)
        for variant in VARIANTS:
            kind = variant.split("+")[0]
            lams = LAMS if variant.endswith("curv") else [0.0]
            best = None
            t0 = time.time()
            for lam in lams:
                P, fwd, hid = train(kind, Xtr, ytr_n, G, p, lam=lam, steps=steps, seed=seed, depth=int(os.environ.get("L9_DEPTH", "2")))
                va = float(jnp.sqrt(jnp.mean((fwd(P, jnp.asarray(Xva)) - yva_n) ** 2)))
                if best is None or va < best[0]:
                    best = (va, lam, P, fwd, hid)
            va, lam, P, fwd, hid = best
            te = float(jnp.sqrt(jnp.mean((fwd(P, jnp.asarray(Xte)) - yte_c) ** 2)))
            tr = float(jnp.sqrt(jnp.mean((fwd(P, jnp.asarray(Xtr)) - ytr_n) ** 2)))
            rec = dict(task=task, d=d, noise=noise, seed=seed, variant=variant, lam=lam, depth=int(os.environ.get("L9_DEPTH", "2")),
                       train_rmse=tr, val_rmse=va, test_rmse=te, params=n_params(P),
                       oog=out_of_grid_fraction(hid, P, Xte), secs=time.time() - t0)
            # measured derivative norms (l_inf input) on 300 test points
            f1 = lambda x: fwd(P, x[None, :])[0]
            Xm = jnp.asarray(Xte[:300])
            try:
                m1, m2, m3 = measured_derivatives(f1, Xm, order3=(d <= 4))
                rec.update(meas_M1=m1, meas_M2=m2, meas_M3=m3)
            except Exception as e:  # noqa
                rec.update(meas_err=str(e))
            if kind in ("rc", "sig"):
                b = rc_network_bounds(P, G, p) if kind == "rc" else sig_network_bounds(P, G, p)
                rec.update(bound_M1=b[0], bound_M2=b[1], bound_M3=b[2])
            results.append(rec)
            print(json.dumps(rec), flush=True)
os.makedirs(outdir, exist_ok=True)
json.dump(results, open(os.path.join(outdir, f"feynman_{task}{SUFFIX}.json"), "w"), indent=1)
