"""E2c: sigmoid-wrapped KAN in the published setup of Southworth et al. (sw.py)
on the same 12 tasks, seeds and data as E2.
Usage: python3 -I exp_sw.py TASK OUTDIR [seeds] [lr] [lams]
Inputs go through the training-set empirical CDF, as in their paper, so the
network sees u = 2 F(x) - 1; certified and measured derivatives are with
respect to u, and test error is against the noiseless target at the test x."""
import sys, json, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from common import TASKS, make_data
from splines import measured_derivatives
import sw

task, outdir = sys.argv[1], sys.argv[2]
seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
lr = float(sys.argv[4]) if len(sys.argv) > 4 else float(os.environ.get("L9_SW_LR", "1e-2"))
LAMS = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
noises = [float(x) for x in os.environ.get("L9_SW_NOISE", "0,0.05").split(",")]
tag = os.environ.get("L9_SW_TAG", "")
d = TASKS[task][0]
results = []
for noise in noises:
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)          # same draws as exp_feynman.py
        Xtr, ytr = make_data(task, 1000, rng)
        Xva, yva = make_data(task, 500, rng)
        Xte, yte = make_data(task, 2000, rng)
        mu, sd = ytr.mean(), ytr.std()
        z = lambda y: (y - mu) / sd
        ytr_n = z(ytr) + noise * rng.standard_normal(len(ytr))
        yva_n = z(yva) + noise * rng.standard_normal(len(yva))
        yte_c = z(yte)
        if os.environ.get("L9_SW_INPUT", "ecdf") == "identity":
            # ablation: inputs are already uniform on [-1, 1], so skip the CDF map
            Utr, Uva, Ute = Xtr, Xva, Xte
        else:
            cdf = sw.ECDF(Xtr, np.random.default_rng(7 + seed))
            Utr, Uva, Ute = cdf(Xtr), cdf(Xva), cdf(Xte)
        t0 = time.time()
        best = None
        for lam in LAMS:
            C, G, ep, _ = sw.train(Utr, ytr_n, Uva, yva_n, lam, lr, seed, depth=int(os.environ.get("L9_SW_DEPTH", "3")))
            va = float(jnp.sqrt(jnp.mean((sw.forward(C, jnp.asarray(Uva), G)[0] - yva_n) ** 2)))
            if best is None or va < best[0]:
                best = (va, lam, C, G, ep)
        va, lam, C, G, ep = best
        f = lambda U: sw.forward(C, jnp.asarray(U), G)[0]
        te = float(jnp.sqrt(jnp.mean((f(Ute) - yte_c) ** 2)))
        tr = float(jnp.sqrt(jnp.mean((f(Utr) - ytr_n) ** 2)))
        hid = sw.forward(C, jnp.asarray(Ute), G)[1]
        oog = sum(int(jnp.sum(jnp.abs(h) > 1.0)) for h in hid) / sum(int(np.prod(h.shape)) for h in hid)
        f1 = lambda u: sw.forward(C, u[None, :], G)[0][0]
        m1, m2, _ = measured_derivatives(f1, jnp.asarray(Ute[:300]), order3=False)
        b1, b2 = sw.bounds(C, G)
        nparam = sum(int(np.prod(c.shape)) for c in C)
        rec = dict(task=task, d=d, depth=int(os.environ.get("L9_SW_DEPTH", "3")), noise=noise, seed=seed, variant=("sw-id+curv" if os.environ.get("L9_SW_INPUT", "ecdf") == "identity" else "sw+curv"), lam=lam, lr=lr, grid=G,
                   epochs=ep, train_rmse=tr, val_rmse=va, test_rmse=te, params=nparam, oog=oog,
                   meas_M1=m1, meas_M2=m2, bound_M1=b1, bound_M2=b2, secs=time.time() - t0)
        results.append(rec)
        print(json.dumps(rec), flush=True)
os.makedirs(outdir, exist_ok=True)
json.dump(results, open(os.path.join(outdir, f"sw_{task}{tag}.json"), "w"), indent=1)
