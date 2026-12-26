"""Summarize E2f (results/signcert): does range closure keep its certificate
lead once the certificate tracks signs through the layers?"""
import json, glob, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "signcert")
rows = [r for f in sorted(glob.glob(os.path.join(R, "signcert_*.json"))) for r in json.load(open(f))]
tasks = sorted({r["task"] for r in rows})
viol = sum(int(r["signtrack"][q] < r["measured"][q] * (1 - 1e-6)) for r in rows for q in (0, 1))
L = [f"# E2f: sign-tracking certificate\n", f"{len(rows)} networks; sign-tracking bound below the measured value: {viol} of {2 * len(rows)}\n"]


def med(t, model, depth, noise, key, q):
    v = [r[key][q] for r in rows if r["task"] == t and r["model"] == model and r["depth"] == depth and r["noise"] == noise]
    return float(np.median(v)) if v else np.nan


for noise in (0.05, 0.0):
    for q in (0, 1):
        L.append(f"\n## M{q + 1}, noise {noise}\n")
        L.append("| Depth | Model | layer-wise / measured | sign-tracking / measured | best / measured |")
        L.append("|---|---|---|---|---|")
        for depth in (2, 3):
            for model in ("rc", "sw"):
                cells = []
                for key in ("layerwise", "signtrack", "best"):
                    rr = [med(t, model, depth, noise, key, q) / med(t, model, depth, noise, "measured", q) for t in tasks]
                    cells.append(f"{np.nanmedian(rr):.2f}")
                L.append(f"| {depth} | {'ours' if model == 'rc' else 'theirs'} | " + " | ".join(cells) + " |")
        for depth in (2, 3):
            for key in ("layerwise", "best"):
                rr = [med(t, "sw", depth, noise, key, q) / med(t, "rc", depth, noise, key, q) for t in tasks]
                rr = [x for x in rr if np.isfinite(x)]
                L.append(f"- depth {depth}, {key}: theirs / ours per-task median {np.median(rr):.2f} "
                         f"(range {min(rr):.2f} to {max(rr):.2f}); ours tighter on {sum(x > 1 for x in rr)} of {len(rr)}")
open(os.path.join(R, "summary_signcert.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
