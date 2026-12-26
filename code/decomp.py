"""E2e: where the certificate's looseness comes from.
Usage: python3 -I decomp.py TASK OUTDIR

For each matched pair from E2d (their recipe without the input map vs our
penalized range-closed network, at two and at three hidden layers), retrain at
the penalty weight that validation picked, check that the certificate is
reproduced, and then rebuild the certificate in stages, each replacing one
worst case by what the trained network actually reaches on the 2,000 test
points:

  A   the certificate (coefficient-difference bound on each edge, worst-case
      sigmoid slopes, sum or convex aggregation of edge bounds)
  A1  each edge's exact sup of |phi^(q)| over the whole grid (dense evaluation)
  B   sigmoid derivative bounds replaced by the largest |u'| and |u''| seen at
      that layer (u = 2 sigma - 1); no change for range-closed networks
  C   each edge's sup taken only over the inputs that edge actually receives
  D   per node, sum_i w_ji |phi_ji^(q)(h_i(x))| maximized at one point x
      (edges no longer at their worst at different points)
  E   the layer recursion evaluated at each point and then maximized (layers
      no longer at their worst at different points); what is left between E
      and M is cancellation of signs through the chain of layers
  M   the measured derivative of the network (l_inf -> R norm, as in E2)

Stages B to D are not certificates; they only say how much each worst case
costs. For the first derivative the stages multiply, so A/M is the product of
the stage ratios; for the second the Faa di Bruno sums mix them, so the order
above is fixed."""
import sys, os, json, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
from common import TASKS, make_data, train
from splines import (bspline_basis, diff_q, compose_bounds, SQUASH_BOUNDS,
                     rc_network_bounds, rc_hidden, measured_derivatives)
import sw

task, outdir = sys.argv[1], sys.argv[2]
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
G_RC, P_RC = 10, 3
d = TASKS[task][0]


def picked():
    """penalty weight picked per (model, depth, noise, seed)"""
    out = {}
    for r in json.load(open(os.path.join(R, "feynman", f"feynman_{task}.json"))):
        if r["variant"] == "rc+curv":
            out[("rc", 2, r["noise"], r["seed"])] = r
    for r in json.load(open(os.path.join(R, "matched", f"feynman_{task}_rc_d3.json"))):
        out[("rc", 3, r["noise"], r["seed"])] = r
    for r in json.load(open(os.path.join(R, "matched", f"sw_{task}_id_d2.json"))):
        out[("sw", 2, r["noise"], r["seed"])] = r
    best = {}
    for f in glob.glob(os.path.join(R, "feynman_sw_id", f"sw_{task}_id*.json")):
        for r in json.load(open(f)):
            k = ("sw", 3, r["noise"], r["seed"])
            if k not in best or r["val_rmse"] < best[k]["val_rmse"]:
                best[k] = r
    out.update(best)
    return out


def edge_derivs(T, C, G, p, q):
    """phi_ji^(q)(T[n, i]) for every edge: T (N, n_in), C (n_out, n_in, nb) -> (N, n_out, n_in)"""
    f = lambda t: bspline_basis(t, G, p)
    one = jnp.ones_like(T)
    if q == 1:
        dB = jax.jvp(f, (T,), (one,))[1]
    else:
        dB = jax.jvp(lambda t: jax.jvp(f, (t,), (one,))[1], (T,), (one,))[1]
    return jnp.einsum("nib,oib->noi", dB, C)


def stage_layers(Cs, ins, zs, G, p, weights, sig):
    """Per-layer (a1, a2) for stages A, A1, C, D and sigmoid bounds for A and B.
    ins[l]: inputs to layer l on the test points; zs[l]: pre-sigmoid values (sw only)."""
    h = 2.0 / G
    dense = jnp.linspace(-1, 1, 4002)
    dense = 0.5 * (dense[1:] + dense[:-1])   # midpoints: no evaluation exactly at a knot or an end
    layers = []
    for l, C in enumerate(Cs):
        n_out, n_in = C.shape[0], C.shape[1]
        w = weights[l]
        st = {}
        st["A"] = [float(jnp.max(jnp.sum(w * jnp.max(jnp.abs(diff_q(C, q)), axis=-1) * h ** -q, axis=1))) for q in (1, 2)]
        Td = jnp.tile(dense[:, None], (1, n_in))
        st["A1"] = [float(jnp.max(jnp.sum(w * jnp.max(jnp.abs(edge_derivs(Td, C, G, p, q)), axis=0), axis=1))) for q in (1, 2)]
        E = [jnp.abs(edge_derivs(ins[l], C, G, p, q)) for q in (1, 2)]
        st["C"] = [float(jnp.max(jnp.sum(w * jnp.max(e, axis=0), axis=1))) for e in E]
        st["D"] = [float(jnp.max(jnp.sum(w[None] * e, axis=2))) for e in E]
        st["Dpt"] = [jnp.max(jnp.sum(w[None] * e, axis=2), axis=1) for e in E]   # per point (N,)
        layers.append(st)
    sig_obs = []
    if sig:
        for z in zs:
            s = jax.nn.sigmoid(z)
            sig_obs.append((float(jnp.max(2 * s * (1 - s))), float(jnp.max(jnp.abs(2 * s * (1 - s) * (1 - 2 * s)))), 0.0))
            layers[len(sig_obs) - 1]["Spt"] = (jnp.max(2 * s * (1 - s), axis=1), jnp.max(jnp.abs(2 * s * (1 - s) * (1 - 2 * s)), axis=1))
    return layers, sig_obs


def compose_pointwise(layers, sig, scale):
    """stage E: the same recursion evaluated at each test point, then maximized"""
    M = None
    L = len(layers)
    for l, st in enumerate(layers):
        a = (st["Dpt"][0], st["Dpt"][1], 0.0)
        M = a if M is None else compose_bounds(M, a)
        if sig and l < L - 1:
            M = compose_bounds(M, (st["Spt"][0], st["Spt"][1], 0.0))
    return float(jnp.max(M[0])) * scale, float(jnp.max(M[1])) * scale


def compose(layers, key, sig, sig_obs, use_obs, scale):
    M = None
    L = len(layers)
    for l, st in enumerate(layers):
        a = tuple(st[key]) + (0.0,)
        M = a if M is None else compose_bounds(M, a)
        if sig and l < L - 1:
            M = compose_bounds(M, sig_obs[l] if use_obs else SQUASH_BOUNDS)
    return M[0] * scale, M[1] * scale


results = []
P = picked()
LIMIT = int(os.environ.get("L9_DECOMP_LIMIT", "0"))
items = sorted(P.items())
if LIMIT:
    items = [it for it in items if it[0][3] == 0 and it[0][2] == 0.05]
for (model, depth, noise, seed), rec in items:
    rng = np.random.default_rng(1000 + seed)
    Xtr, ytr = make_data(task, 1000, rng)
    Xva, yva = make_data(task, 500, rng)
    Xte, yte = make_data(task, 2000, rng)
    mu, sd = ytr.mean(), ytr.std()
    z = lambda y: (y - mu) / sd
    ytr_n = z(ytr) + noise * rng.standard_normal(len(ytr))
    yva_n = z(yva) + noise * rng.standard_normal(len(yva))
    t0 = time.time()
    X = jnp.asarray(Xte)
    if model == "sw":
        Cs, G, _, _ = sw.train(Xtr, ytr_n, Xva, yva_n, rec["lam"], 3e-3, seed, depth=depth)
        b_ref = sw.bounds(Cs, G)
        hdn = [X]
        zs = []
        hcur = X
        for li, C in enumerate(Cs):
            zz = jnp.einsum("nib,oib->no", bspline_basis(hcur, G, sw.P_DEG), C)
            if li < len(Cs) - 1:
                zs.append(zz)
                hcur = 2 * jax.nn.sigmoid(zz) - 1
                hdn.append(hcur)
        weights = [jnp.ones(C.shape[:2]) for C in Cs]
        layers, sig_obs = stage_layers(Cs, hdn, zs, G, sw.P_DEG, weights, True)
        scale, sig = 1.0, True
        f1 = lambda x: sw.forward(Cs, x[None, :], G)[0][0]
    else:
        Pp, fwd, _ = train("rc", Xtr, ytr_n, G_RC, P_RC, lam=rec["lam"], steps=2000, seed=seed, depth=depth)
        b_ref = rc_network_bounds(Pp, G_RC, P_RC)[:2]
        hdn = [X] + rc_hidden(Pp, X, G_RC, P_RC)[:-1]
        weights = [jax.nn.softmax(W, axis=1) for W in Pp["W"]]
        layers, sig_obs = stage_layers(Pp["C"], hdn, None, G_RC, P_RC, weights, False)
        scale, sig = float(jnp.max(jnp.abs(Pp["alpha"]))), False
        f1 = lambda x: fwd(Pp, x[None, :])[0]
    m1, m2, _ = measured_derivatives(f1, X, order3=False)
    st = {"A": compose(layers, "A", sig, sig_obs, False, scale),
          "A1": compose(layers, "A1", sig, sig_obs, False, scale),
          "B": compose(layers, "A1", sig, sig_obs, True, scale),
          "C": compose(layers, "C", sig, sig_obs, True, scale),
          "D": compose(layers, "D", sig, sig_obs, True, scale),
          "E": compose_pointwise(layers, sig, scale),
          "M": (m1, m2)}
    out = dict(task=task, d=d, model=model, depth=depth, noise=noise, seed=seed, lam=rec["lam"],
               bound_recorded=[rec["bound_M1"], rec["bound_M2"]], bound_now=[float(b_ref[0]), float(b_ref[1])],
               stages={k: [float(v[0]), float(v[1])] for k, v in st.items()},
               sig_obs=[list(s[:2]) for s in sig_obs], secs=time.time() - t0)
    results.append(out)
    print(json.dumps(out), flush=True)
os.makedirs(outdir, exist_ok=True)
json.dump(results, open(os.path.join(outdir, f"decomp_{task}.json"), "w"), indent=1)
