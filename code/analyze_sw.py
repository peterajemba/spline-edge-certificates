"""Compare the Southworth-setup baseline (E2c, results/feynman_sw) with the E2
families on the same tasks, seeds and data. Writes results/feynman_sw/summary_sw.md."""
import json, glob, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rows = []
for sub in ("feynman", "feynman_sig"):
    for f in sorted(glob.glob(os.path.join(R, sub, "*.json"))):
        rows += json.load(open(f))
# sw: main grid plus the extension to smaller weights (their protocol extends the
# grid where the best weight lies at an end); per run keep the best validation RMSE
sw = {}
for f in sorted(glob.glob(os.path.join(R, "feynman_sw", "sw_*.json"))):
    for r in json.load(open(f)):
        k = (r["task"], r["noise"], r["seed"])
        if k not in sw or r["val_rmse"] < sw[k]["val_rmse"]:
            sw[k] = r
rows += list(sw.values())
for f in sorted(glob.glob(os.path.join(R, "feynman_sw_id", "sw_*.json"))):
    rows += json.load(open(f))
# E2d matched depth and size (results/matched)
for f in sorted(glob.glob(os.path.join(R, "matched", "*.json"))):
    for r in json.load(open(f)):
        r = dict(r)
        r["variant"] = "sw-id-d2+curv" if r["variant"] == "sw-id+curv" else ("rc-d3+curv" if r["variant"] == "rc+curv" else r["variant"])
        rows.append(r)
V = ["kan", "kan+curv", "rc", "rc+curv", "sig", "sig+curv", "sw+curv"] + [v for v in ("sw-id+curv", "sw-id-d2+curv", "rc-d3+curv") if any(r["variant"] == v for r in rows)]
tasks = sorted(set(r["task"] for r in rows if r["variant"] == "sw+curv"), key=lambda t: (t.startswith("toy"), t))
out = [f"# E2c: sigmoid-wrapped KAN in Southworth et al.'s setup ({len(tasks)} tasks)\n"]


def med(t, noise, v, key="test_rmse"):
    xs = [r[key] for r in rows if r["task"] == t and r["noise"] == noise and r["variant"] == v and r.get(key) is not None]
    return np.median(xs) if xs else np.nan


for noise in (0.0, 0.05):
    out.append(f"\n## Test RMSE, median of seeds, noise {noise}\n")
    out.append("| Task | " + " | ".join(V) + " |")
    out.append("|" + "---|" * (len(V) + 1))
    for t in tasks:
        out.append(f"| {t} | " + " | ".join(f"{med(t, noise, v):.4f}" for v in V) + " |")
    for v in V:
        rat = [med(t, noise, v) / med(t, noise, "kan") for t in tasks]
        rat = [x for x in rat if np.isfinite(x)]
        out.append(f"- geometric-mean ratio {v}/kan: {np.exp(np.mean(np.log(rat))):.3f} over {len(rat)} tasks")
    rat = [med(t, noise, "sw+curv") / med(t, noise, "rc+curv") for t in tasks]
    out.append(f"- geometric-mean ratio sw+curv/rc+curv: {np.exp(np.mean(np.log(rat))):.3f}; sw better on {sum(x < 1 for x in rat)} of {len(rat)} tasks")
    for v, refs in (("sw+curv", ("sig+curv", "rc+curv")), ("sw-id+curv", ("sig+curv", "rc+curv", "rc-d3+curv")), ("sw-id-d2+curv", ("rc+curv",)), ("rc-d3+curv", ("rc+curv",))):
        if v not in V:
            continue
        for ref in [x for x in refs if x in V]:
            rat = [med(t, noise, v) / med(t, noise, ref) for t in tasks]
            rat = [x for x in rat if np.isfinite(x)]
            out.append(f"- geometric-mean ratio {v}/{ref}: {np.exp(np.mean(np.log(rat))):.3f}; {v} better on {sum(x < 1 for x in rat)} of {len(rat)}")

out.append("\n## Certified bound / measured value (bound must be >= measured)\n")
out.append("| Variant | q | runs | violations | median ratio | min ratio | max ratio |")
out.append("|---|---|---|---|---|---|---|")
for v in [x for x in ("rc+curv", "rc-d3+curv", "sig+curv", "sw+curv", "sw-id+curv", "sw-id-d2+curv") if x in V]:
    for q in (1, 2):
        pairs = [(r[f"bound_M{q}"], r[f"meas_M{q}"]) for r in rows if r["variant"] == v and r["task"] in tasks
                 and r.get(f"meas_M{q}") is not None and r.get(f"bound_M{q}") is not None]
        ratios = np.array([b / m for b, m in pairs if m > 0])
        viol = sum(1 for b, m in pairs if m > b * (1 + 1e-4))
        out.append(f"| {v} | {q} | {len(pairs)} | {viol} | {np.median(ratios):.1f} | {ratios.min():.2f} | {ratios.max():.1f} |")

out.append("\n## Certified bound values, median over tasks of the median over seeds, noise 0.05\n")
for q in (1, 2):
    vals = {v: np.median([med(t, 0.05, v, f"bound_M{q}") for t in tasks]) for v in [x for x in ("rc+curv", "rc-d3+curv", "sig+curv", "sw+curv", "sw-id+curv", "sw-id-d2+curv") if x in V]}
    out.append(f"- M{q}: " + ", ".join(f"{v} {vals[v]:.3g}" for v in vals)
               + f"; sw/rc {vals['sw+curv'] / vals['rc+curv']:.1f}")
    per = [med(t, 0.05, "sw+curv", f"bound_M{q}") / med(t, 0.05, "rc+curv", f"bound_M{q}") for t in tasks]
    out.append(f"  per-task sw/rc ratio: median {np.median(per):.1f}, range {np.min(per):.1f} to {np.max(per):.1f}")

out.append("\n## Other\n")
for noise in (0.0, 0.05):
    xs = [r["oog"] for r in rows if r["variant"] == "sw+curv" and r["noise"] == noise]
    out.append(f"- hidden values outside the grid, sw+curv, noise {noise}: max {100 * max(xs):.3f}% over {len(xs)} runs")
lams = [r["lam"] for r in rows if r["variant"] == "sw+curv"]
out.append("- picked lambda counts: " + ", ".join(f"{l:g}: {lams.count(l)}" for l in sorted(set(lams))))
ep = [r["epochs"] for r in rows if r["variant"] == "sw+curv"]
out.append(f"- epochs used: median {np.median(ep):.0f}, min {min(ep)}, max {max(ep)} (budget 300)")
pa = {t: next(r["params"] for r in rows if r["variant"] == "sw+curv" and r["task"] == t) for t in tasks}
out.append("- parameters (sw+curv, final grid): " + ", ".join(f"{t} {pa[t]}" for t in tasks))
sec = [r["secs"] for r in rows if r["variant"] == "sw+curv"]
out.append(f"- seconds per run (5 penalty weights): median {np.median(sec):.0f}")
os.makedirs(os.path.join(R, "feynman_sw"), exist_ok=True)
open(os.path.join(R, "feynman_sw", "summary_sw.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

# matched-size per-task certificate ratios, noise 0.05
pairs = [("sw-id-d2+curv", "rc+curv"), ("sw-id+curv", "rc-d3+curv")]
extra = ["\n## Matched depth and size: per-task certificate ratio (theirs / ours), noise 0.05\n"]
for a, b in pairs:
    if a in V and b in V:
        for q in (1, 2):
            per = [med(t, 0.05, a, f"bound_M{q}") / med(t, 0.05, b, f"bound_M{q}") for t in tasks]
            per = [x for x in per if np.isfinite(x)]
            if per:
                extra.append(f"- {a} / {b}, M{q}: median {np.median(per):.1f}, range {np.min(per):.1f} to {np.max(per):.1f} over {len(per)} tasks")
        pa = [next((r["params"] for r in rows if r["variant"] == a and r["task"] == t), None) for t in tasks]
        pb = [next((r["params"] for r in rows if r["variant"] == b and r["task"] == t), None) for t in tasks]
        extra.append(f"- params {a}: {pa}; {b}: {pb}")
open(os.path.join(R, "feynman_sw", "summary_sw.md"), "a").write("\n".join(extra) + "\n")
print("\n".join(extra))
