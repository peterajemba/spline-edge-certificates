"""Summarize E2-E4 results into markdown tables (results/summary.md)."""
import json, glob, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
out = []
V = ["mlp", "kan", "kan+curv", "rc", "rc+curv"]

rows = []
for f in sorted(glob.glob(os.path.join(R, "feynman", "feynman_*.json"))) + sorted(glob.glob(os.path.join(R, "feynman_sig", "feynman_*.json"))):
    rows += json.load(open(f))
if any(r["variant"].startswith("sig") for r in rows):
    V = V + ["sig", "sig+curv"]
if rows:
    tasks = sorted(set(r["task"] for r in rows), key=lambda t: (t.startswith("toy"), t))
    for noise in (0.0, 0.05):
        out.append(f"\n### Test RMSE (standardized target, median of seeds), noise {noise}\n")
        out.append("| Task | d | " + " | ".join(V) + " | best |")
        out.append("|" + "---|" * (len(V) + 3))
        wins = {v: 0 for v in V}
        for t in tasks:
            med = {}
            for v in V:
                xs = [r["test_rmse"] for r in rows if r["task"] == t and r["noise"] == noise and r["variant"] == v]
                med[v] = np.median(xs) if xs else np.nan
            best = min(V, key=lambda v: med[v]); wins[best] += 1
            d = next(r["d"] for r in rows if r["task"] == t)
            out.append(f"| {t} | {d} | " + " | ".join(f"{med[v]:.4f}" for v in V) + f" | {best} |")
        out.append("\nWins: " + ", ".join(f"{v} {wins[v]}" for v in V))
        # geometric-mean ratio to kan
        for v in V:
            ratios = []
            for t in tasks:
                a = np.median([r["test_rmse"] for r in rows if r["task"] == t and r["noise"] == noise and r["variant"] == v])
                b = np.median([r["test_rmse"] for r in rows if r["task"] == t and r["noise"] == noise and r["variant"] == "kan"])
                ratios.append(a / b)
            out.append(f"- geometric-mean RMSE ratio {v}/kan: {np.exp(np.mean(np.log(ratios))):.3f}")
    out.append("\n### Hidden values outside the grid (share of test-set hidden values, mean over tasks and seeds)\n")
    for v in [x for x in V if x != "mlp"]:
        for noise in (0.0, 0.05):
            xs = [r["oog"] for r in rows if r["variant"] == v and r["noise"] == noise and r["oog"] is not None]
            out.append(f"- {v}, noise {noise}: mean {100*np.mean(xs):.3f}%, max {100*np.max(xs):.3f}% over {len(xs)} runs")
    out.append("\n### Certified bound / measured value (range-closed runs; bound must be >= measured)\n")
    out.append("| Variant | q | runs | violations | median ratio | min ratio | max ratio |")
    out.append("|---|---|---|---|---|---|---|")
    for v in [x for x in ["rc", "rc+curv", "sig", "sig+curv"] if x in V]:
        for q in (1, 2, 3):
            pairs = [(r[f"bound_M{q}"], r[f"meas_M{q}"]) for r in rows if r["variant"] == v and r.get(f"meas_M{q}") is not None and r.get(f"bound_M{q}") is not None]
            ratios = np.array([b / m for b, m in pairs if m > 0])
            viol = sum(1 for b, m in pairs if m > b * (1 + 1e-4))
            out.append(f"| {v} | {q} | {len(pairs)} | {viol} | {np.median(ratios):.1f} | {ratios.min():.2f} | {ratios.max():.1f} |")
    out.append("\n### Measured network curvature M2 (median over tasks of the median over seeds), noise 0.05\n")
    for v in V:
        meds = []
        for t in tasks:
            xs = [r["meas_M2"] for r in rows if r["task"] == t and r["noise"] == 0.05 and r["variant"] == v and r.get("meas_M2") is not None]
            if xs: meds.append(np.median(xs))
        out.append(f"- {v}: {np.median(meds):.1f}")
    out.append("\n### Parameter counts (example task with d = 3)\n")
    for v in V:
        xs = [r["params"] for r in rows if r["variant"] == v and r["d"] == 3]
        if xs: out.append(f"- {v}: {xs[0]}")

g = []
for f in sorted(glob.glob(os.path.join(R, "grid", "grid_*.json"))):
    g += json.load(open(f))
if g:
    out.append("\n### Grid sweep (median over seeds)\n")
    out.append("| Task | penalty | G | test RMSE (clean) | gap (test - train MSE) | bound M1 | bound M2 | measured M2 | Zhang-Zhou measure | earlier variant |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for kind in sorted(set(r.get("kind", "rc") for r in g)):
     for t in sorted(set(r["task"] for r in g)):
        for lam in (0.0, 1e-6):
            for G in (5, 10, 20, 40):
                xs = [r for r in g if r.get("kind", "rc") == kind and r["task"] == t and r["lam"] == lam and r["G"] == G]
                if not xs: continue
                m = lambda k: np.median([r[k] for r in xs])
                zz = m('zz') if xs[0].get('zz') is not None else float('nan')
                zx = m('zz_exact') if xs[0].get('zz_exact') is not None else float('nan')
                out.append(f"| {kind} {t} | {'curv' if lam else 'none'} | {G} | {m('test_rmse_clean'):.4f} | {m('gap'):.5f} | {m('bound_M1'):.1f} | {m('bound_M2'):.0f} | {m('meas_M2'):.1f} | {zx:.0f} | {zz:.0f} |")

s = os.path.join(R, "shapes", "shapes.json")
if os.path.exists(s):
    sh = json.load(open(s))
    for extra in glob.glob(os.path.join(R, "shapes", "shapes_pen_*.json")) + glob.glob(os.path.join(R, "shapes", "shapes_base.json")):
        sh += json.load(open(extra))
    out.append("\n### Frustum family (mean over seeds; lengths in units of the frustum's base semi-axis)\n")
    out.append("| Model | params | test RMSE | hole RMSE | twist error (deg, mean / max) | bend error (mean / max) |")
    out.append("|---|---|---|---|---|---|")
    for mdl in ["ssn", "ssn+curv", "rc_flat", "rc_flat+curv", "kan", "kan+curv", "sig", "sig+curv", "mlp", "mlp+wd1e-4", "mlp+wd1e-3"]:
        xs = [r for r in sh if r["model"] == mdl]
        if not xs: continue
        m = lambda k: np.mean([r[k] for r in xs])
        out.append(f"| {mdl} | {xs[0]['params']} | {m('test_rmse'):.4f} | {m('hole_rmse'):.4f} | {m('twist_err_deg_mean'):.2f} / {m('twist_err_deg_max'):.2f} | {m('bend_err_mean'):.4f} / {m('bend_err_max'):.4f} |")
    for mname in ("ssn", "ssn+curv"):
      certs = [c for r in sh if r["model"] == mname for c in r.get("certs", [])]
      if certs:
        out.append(f"\n### {mname} certificates on the 16 test codes (all seeds)\n")
        f = lambda k, certs=certs: np.array([c[k] for c in certs])
        out.append(f"- n seeds: {len([r for r in sh if r['model'] == mname])}, M1 median {np.median(f('M1')):.2f}, M2 median {np.median(f('M2')):.1f}")
        out.append(f"- centroid slope: measured max {f('max_abs_dCx').max():.3f}, certificate (2 M1) median {np.median(f('bound_dC')):.2f}; violations {int(np.sum(f('max_abs_dCx') > f('bound_dC')))}")
        out.append(f"- centroid curvature: measured max {f('max_abs_d2Cx').max():.3f}, certificate (4 M2) median {np.median(f('bound_d2C')):.1f}; violations {int(np.sum(f('max_abs_d2Cx') > f('bound_d2C')))}")
        out.append(f"- twist rate: measured max {f('max_abs_dpsi').max():.3f} rad per unit s, certificate min over s median {np.median(f('min_twist_rate_bound')):.2f}; violations {int(np.sum(f('max_abs_dpsi') > f('min_twist_rate_bound')))} (checked against the smallest certificate along s, a stricter test than pointwise)")
        out.append(f"- dominant-point twist error vs truth: mean {np.degrees(np.mean([abs(c['twist_dp']-c['tau']) for c in certs])):.2f} deg; bend error mean {np.mean([abs(c['bend_dp']-c['kap']) for c in certs]):.4f}")

txt = "\n".join(out)
open(os.path.join(R, "summary.md"), "w").write(txt)
print(txt)
