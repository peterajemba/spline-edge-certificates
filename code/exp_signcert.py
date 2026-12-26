"""E2f: sign-tracking certificate (signcert.py) on the E2d matched pairs.
Usage: python3 -I exp_signcert.py TASK OUTDIR [budget]
Retrains each network at its chosen penalty weight (as decomp.py does), saves
its parameters, and reports for M1 and M2: the layer-wise certificate, the
sign-tracking certificate, the better of the two (both are valid), and the
measured value on the 2,000 test points."""
import sys, os, json, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from common import TASKS, make_data, train
from splines import rc_network_bounds, measured_derivatives
import sw, signcert as sc

task, outdir = sys.argv[1], sys.argv[2]
budget = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
os.makedirs(os.path.join(outdir, "params"), exist_ok=True)
d = TASKS[task][0]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decomp.py")).read().split("def edge_derivs")[0].split("task, outdir = sys.argv[1], sys.argv[2]")[1].replace("d = TASKS[task][0]", ""))
P = picked()
only = os.environ.get("L9_SC_ONLY")
results = []
for (model, depth, noise, seed), rec in sorted(P.items()):
    if only and f"{model}{depth}" not in only.split(","):
        continue
    if os.environ.get("L9_SC_ONE") and (seed != 0 or noise != 0.05):
        continue
    rng = np.random.default_rng(1000 + seed)
    Xtr, ytr = make_data(task, 1000, rng)
    Xva, yva = make_data(task, 500, rng)
    Xte, yte = make_data(task, 2000, rng)
    mu, sdv = ytr.mean(), ytr.std()
    z = lambda y: (y - mu) / sdv
    ytr_n = z(ytr) + noise * rng.standard_normal(len(ytr))
    yva_n = z(yva) + noise * rng.standard_normal(len(yva))
    X = jnp.asarray(Xte)
    t0 = time.time()
    if model == "sw":
        Cs, G, _, _ = sw.train(Xtr, ytr_n, Xva, yva_n, rec["lam"], 3e-3, seed, depth=depth)
        lw = sw.bounds(Cs, G)
        net = sc.Net([np.array(C) for C in Cs], [np.ones(C.shape[:2]) for C in Cs], G, sw.P_DEG, sig=True)
        f1 = lambda x: sw.forward(Cs, x[None, :], G)[0][0]
        np.savez(os.path.join(outdir, "params", f"{task}_{model}{depth}_n{noise}_s{seed}.npz"), G=G, *[np.array(C) for C in Cs])
    else:
        Pp, fwd, _ = train("rc", Xtr, ytr_n, 10, 3, lam=rec["lam"], steps=2000, seed=seed, depth=depth)
        lw = rc_network_bounds(Pp, 10, 3)[:2]
        ws = [np.array(jax.nn.softmax(W, axis=1)) for W in Pp["W"]]
        net = sc.Net([np.array(C) for C in Pp["C"]], ws, 10, 3, sig=False, scale=float(jnp.max(jnp.abs(Pp["alpha"]))))
        f1 = lambda x: fwd(Pp, x[None, :])[0]
        np.savez(os.path.join(outdir, "params", f"{task}_{model}{depth}_n{noise}_s{seed}.npz"),
                 alpha=np.array(Pp["alpha"]), *([np.array(C) for C in Pp["C"]] + ws))
    t1 = time.time()
    m1, m2, _ = measured_derivatives(f1, X, order3=False)
    s1, n1 = sc.certify(net, d, 0, budget)
    s2, n2 = sc.certify(net, d, 1, budget)
    out = dict(task=task, d=d, model=model, depth=depth, noise=noise, seed=seed, lam=rec["lam"],
               layerwise=[float(lw[0]), float(lw[1])], signtrack=[s1, s2],
               best=[min(float(lw[0]), s1), min(float(lw[1]), s2)], measured=[m1, m2],
               boxes=[n1, n2], train_secs=t1 - t0, cert_secs=time.time() - t1)
    results.append(out)
    print(json.dumps(out), flush=True)
json.dump(results, open(os.path.join(outdir, f"signcert_{task}.json"), "w"), indent=1)
