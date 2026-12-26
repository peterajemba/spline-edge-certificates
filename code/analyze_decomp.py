"""Summarize E2e (results/decomp): stage ratios of the certificate and how much
of the gap between their recipe and ours each stage carries."""
import json, glob, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "decomp")
rows = [r for f in sorted(glob.glob(os.path.join(R, "decomp_*.json"))) for r in json.load(open(f))]
STEPS = [("A", "A1", "coefficient-difference bound vs exact edge sup"),
         ("A1", "B", "worst-case sigmoid slope vs largest seen"),
         ("B", "C", "edge sup over whole grid vs over inputs received"),
         ("C", "D", "edges at their worst at different points"),
         ("D", "E", "layers at their worst at different points"),
         ("E", "M", "signs cancelling through the chain of layers"),
         ("A", "M", "total: certificate / measured")]
tasks = sorted({r["task"] for r in rows})
lines = ["# E2e: where the certificate's looseness comes from\n",
         f"{len(rows)} retrained networks; recorded certificates reproduced: "
         f"{sum(abs(r['bound_now'][0] - r['bound_recorded'][0]) <= 1e-4 * abs(r['bound_recorded'][0]) for r in rows)} of {len(rows)}\n"]


def per_task(model, depth, noise, a, b, q):
    out = {}
    for t in tasks:
        v = [r["stages"][a][q] / r["stages"][b][q] for r in rows
             if r["task"] == t and r["model"] == model and r["depth"] == depth and r["noise"] == noise and r["stages"][b][q] > 0]
        if v:
            out[t] = float(np.median(v))
    return out


for q in (0, 1):
    for noise in (0.05, 0.0):
        lines.append(f"\n## M{q + 1}, noise {noise}: median over tasks of the stage ratio (theirs | ours | theirs/ours)\n")
        lines.append("| Stage | depth 2 theirs | depth 2 ours | depth 2 gap | depth 3 theirs | depth 3 ours | depth 3 gap |")
        lines.append("|---|---|---|---|---|---|---|")
        for a, b, name in STEPS:
            cells = []
            for depth in (2, 3):
                s = per_task("sw", depth, noise, a, b, q)
                r_ = per_task("rc", depth, noise, a, b, q)
                common = [t for t in s if t in r_]
                gap = [s[t] / r_[t] for t in common]
                cells += [f"{np.median(list(s.values())):.2f}", f"{np.median(list(r_.values())):.2f}",
                          f"{np.median(gap):.2f}" if gap else "-"]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

lines.append("\n## Largest sigmoid derivatives seen (u = 2 sigma - 1; worst case 0.5 and 0.192)\n")
s1 = [x[0] for r in rows if r["model"] == "sw" for x in r["sig_obs"]]
s2 = [x[1] for r in rows if r["model"] == "sw" for x in r["sig_obs"]]
lines.append(f"- u': median {np.median(s1):.4f}, min {np.min(s1):.4f} over {len(s1)} layers")
lines.append(f"- u'': median {np.median(s2):.4f}, min {np.min(s2):.4f} over {len(s2)} layers")
open(os.path.join(R, "summary_decomp.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
