"""E3: real regression data (realdata.py), 5 seeds, two hidden layers of width 8
for every spline network. Usage: python3 -I exp_real.py DATASET SEED OUTDIR [budget]
Families: rc+curv (ours), sw-id (Southworth et al.'s recipe without its input
map, two hidden layers), sw (their recipe with its input map, accuracy only,
since its certificate is with respect to mapped inputs), kan+curv, mlp.
For rc+curv and sw-id: layer-wise and sign-tracking certificates of M1 and M2
on [-1, 1]^d, and measured values on the test points."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from common import train
from splines import rc_network_bounds, measured_derivatives, n_params
import sw, signcert as sc, realdata

name, seed, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
budget = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
Xtr, ytr, Xva, yva, Xte, yte, info = realdata.load(name, seed)
d = Xtr.shape[1]
LAMS = [1e-6, 1e-5, 1e-4, 1e-3]
SW_LAMS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - b) ** 2)))
Xm = jnp.asarray(Xte[:2000])
out = []


def certs(net, f1, lw):
    m1, m2, _ = measured_derivatives(f1, Xm, order3=False)
    s1 = sc.certify(net, d, 0, budget)[0]
    s2 = sc.certify(net, d, 1, budget)[0]
    return dict(layerwise=[float(lw[0]), float(lw[1])], signtrack=[s1, s2], measured=[m1, m2])


for variant in ("rc+curv", "kan+curv", "mlp"):
    t0 = time.time()
    kind = variant.split("+")[0]
    best = None
    for lam in (LAMS if variant.endswith("curv") else [0.0]):
        P, fwd, _ = train(kind, Xtr, ytr, 10, 3, lam=lam, steps=2000, seed=seed, depth=2)
        va = rmse(fwd(P, jnp.asarray(Xva)), yva)
        if best is None or va < best[0]:
            best = (va, lam, P, fwd)
    va, lam, P, fwd = best
    rec = dict(dataset=name, d=d, seed=seed, variant=variant, lam=lam, val_rmse=va,
               test_rmse=rmse(fwd(P, jnp.asarray(Xte)), yte), test_rmse_units=rmse(fwd(P, jnp.asarray(Xte)), yte) * info["sd"],
               params=n_params(P))
    if kind == "rc":
        ws = [np.array(jax.nn.softmax(W, axis=1)) for W in P["W"]]
        net = sc.Net([np.array(C) for C in P["C"]], ws, 10, 3, sig=False, scale=float(jnp.max(jnp.abs(P["alpha"]))))
        rec.update(certs(net, lambda x: fwd(P, x[None, :])[0], rc_network_bounds(P, 10, 3)[:2]))
    rec["secs"] = time.time() - t0
    out.append(rec); print(json.dumps(rec), flush=True)

for variant in ("sw-id", "sw"):
    t0 = time.time()
    if variant == "sw":
        cdf = sw.ECDF(Xtr, np.random.default_rng(7 + seed))
        Utr, Uva, Ute = cdf(Xtr), cdf(Xva), cdf(Xte)
    else:
        Utr, Uva, Ute = Xtr, Xva, Xte
    best = None
    for lam in SW_LAMS:
        C, G, ep, _ = sw.train(Utr, ytr, Uva, yva, lam, 3e-3, seed, depth=2)
        va = rmse(sw.forward(C, jnp.asarray(Uva), G)[0], yva)
        if best is None or va < best[0]:
            best = (va, lam, C, G)
    va, lam, C, G = best
    te = rmse(sw.forward(C, jnp.asarray(Ute), G)[0], yte)
    rec = dict(dataset=name, d=d, seed=seed, variant=variant, lam=lam, grid=G, val_rmse=va, test_rmse=te,
               test_rmse_units=te * info["sd"], params=sum(int(np.prod(c.shape)) for c in C))
    if variant == "sw-id":
        net = sc.Net([np.array(c) for c in C], [np.ones(c.shape[:2]) for c in C], G, sw.P_DEG, sig=True)
        rec.update(certs(net, lambda x: sw.forward(C, x[None, :], G)[0][0], sw.bounds(C, G)))
    rec["secs"] = time.time() - t0
    out.append(rec); print(json.dumps(rec), flush=True)

os.makedirs(outdir, exist_ok=True)
json.dump(out, open(os.path.join(outdir, f"real_{name}_s{seed}.json"), "w"), indent=1)
