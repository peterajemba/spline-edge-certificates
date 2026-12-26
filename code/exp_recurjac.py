"""E2g/E3b: RecurJac-style backward recursion (signcert.certify_backward) against
the sign-tracking certificate (forward mode, Theorem 2c), first derivative,
same boxes scheme and budget (16,384).
Usage: python3 -I exp_recurjac.py feynman TASK OUTDIR   (saved params from results/signcert)
       python3 -I exp_recurjac.py real DATASET SEED OUTDIR   (retrains at the chosen weight)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import signcert as sc

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
mode = sys.argv[1]
out = []
if mode == "feynman":
    task, outdir = sys.argv[2], sys.argv[3]
    for r in json.load(open(f"{R}/signcert/signcert_{task}.json")):
        z = np.load(f"{R}/signcert/params/{r['task']}_{r['model']}{r['depth']}_n{r['noise']}_s{r['seed']}.npz")
        arrs = [z[f"arr_{i}"] for i in range(len([k for k in z.files if k.startswith('arr_')]))]
        if r["model"] == "sw":
            net = sc.Net(arrs, [np.ones(C.shape[:2]) for C in arrs], int(z["G"]), 2, sig=True)
        else:
            L = len(arrs) // 2
            net = sc.Net(arrs[:L], arrs[L:], 10, 3, sig=False, scale=float(np.max(np.abs(z["alpha"]))))
        t0 = time.time()
        bw = sc.certify_backward(net, r["d"], 16384)[0]
        rec = dict(task=task, model=r["model"], depth=r["depth"], noise=r["noise"], seed=r["seed"],
                   forward=r["signtrack"][0], backward=bw, layerwise=r["layerwise"][0], measured=r["measured"][0], secs=time.time() - t0)
        out.append(rec); print(json.dumps(rec), flush=True)
    name = f"rj_feynman_{task}.json"
else:
    import jax, jax.numpy as jnp
    from common import train
    from splines import measured_derivatives
    import sw, realdata
    ds, seed, outdir = sys.argv[2], int(sys.argv[3]), sys.argv[4]
    Xtr, ytr, Xva, yva, Xte, yte, info = realdata.load(ds, seed)
    d = Xtr.shape[1]
    prev = {r["variant"]: r for r in json.load(open(f"{R}/real/real_{ds}_s{seed}.json"))}
    os.makedirs(os.path.join(outdir, "params"), exist_ok=True)
    Xm = jnp.asarray(Xte[:2000])
    for variant in ("rc+curv", "sw-id"):
        t0 = time.time()
        lam = prev[variant]["lam"]
        if variant == "rc+curv":
            P, fwd, _ = train("rc", Xtr, ytr, 10, 3, lam=lam, steps=2000, seed=seed, depth=2)
            ws = [np.array(jax.nn.softmax(W, axis=1)) for W in P["W"]]
            net = sc.Net([np.array(C) for C in P["C"]], ws, 10, 3, sig=False, scale=float(jnp.max(jnp.abs(P["alpha"]))))
            f1 = lambda x: fwd(P, x[None, :])[0]
            np.savez(os.path.join(outdir, "params", f"{ds}_rc_s{seed}.npz"), alpha=np.array(P["alpha"]), *([np.array(C) for C in P["C"]] + ws))
        else:
            C, G, _, _ = sw.train(Xtr, ytr, Xva, yva, lam, 3e-3, seed, depth=2)
            net = sc.Net([np.array(c) for c in C], [np.ones(c.shape[:2]) for c in C], G, sw.P_DEG, sig=True)
            f1 = lambda x: sw.forward(C, x[None, :], G)[0][0]
            np.savez(os.path.join(outdir, "params", f"{ds}_sw_s{seed}.npz"), G=G, *[np.array(c) for c in C])
        m1 = measured_derivatives(f1, Xm, order3=False)[0]
        fw = sc.certify(net, d, 0, 16384)[0]
        bw = sc.certify_backward(net, d, 16384)[0]
        rec = dict(dataset=ds, seed=seed, model=("rc" if variant == "rc+curv" else "sw"), forward=fw, backward=bw,
                   forward_recorded=prev[variant]["signtrack"][0], layerwise=prev[variant]["layerwise"][0], measured=m1, secs=time.time() - t0)
        out.append(rec); print(json.dumps(rec), flush=True)
    name = f"rj_real_{ds}_s{seed}.json"
os.makedirs(outdir, exist_ok=True)
json.dump(out, open(os.path.join(outdir, name), "w"), indent=1)
