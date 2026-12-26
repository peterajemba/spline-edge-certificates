"""Summarize E3 (results/real): accuracy and certificates on public regression data."""
import json, glob, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "real")
rows = [r for f in sorted(glob.glob(os.path.join(R, "real_*.json"))) for r in json.load(open(f))]
sets = ["airfoil", "concrete", "california"]
units = {"airfoil": "dB", "concrete": "MPa", "california": "USD"}
V = ["rc+curv", "sw-id", "sw", "kan+curv", "mlp"]
L = ["# E3: public regression data, 5 seeds, two hidden layers of width 8\n",
     "## Test RMSE in the target's units, mean +- sd over seeds (params)\n",
     "| Data set | " + " | ".join(V) + " |", "|---" * (len(V) + 1) + "|"]
for s in sets:
    cells = []
    for v in V:
        x = [r["test_rmse_units"] for r in rows if r["dataset"] == s and r["variant"] == v]
        p = [r["params"] for r in rows if r["dataset"] == s and r["variant"] == v]
        cells.append(f"{np.mean(x):.4g} +- {np.std(x):.2g} ({int(np.median(p))})" if x else "-")
    L.append(f"| {s} ({units[s]}) | " + " | ".join(cells) + " |")
L.append("\n## Certificates: median over seeds of certified / measured, and theirs / ours (per seed, then median)\n")
L.append("| Data set | q | ours layer-wise | ours sign-tracking | theirs layer-wise | theirs sign-tracking | theirs/ours best | ours tighter |")
L.append("|---|---|---|---|---|---|---|---|")
viol = 0
for s in sets:
    for q in (0, 1):
        def get(v, key):
            return {r["seed"]: r[key][q] for r in rows if r["dataset"] == s and r["variant"] == v}
        o_lw, o_st, o_m = get("rc+curv", "layerwise"), get("rc+curv", "signtrack"), get("rc+curv", "measured")
        t_lw, t_st, t_m = get("sw-id", "layerwise"), get("sw-id", "signtrack"), get("sw-id", "measured")
        seeds = sorted(set(o_lw) & set(t_lw))
        if not seeds:
            continue
        viol += sum(o_st[k] < o_m[k] * (1 - 1e-6) for k in seeds) + sum(t_st[k] < t_m[k] * (1 - 1e-6) for k in seeds)
        ob = {k: min(o_lw[k], o_st[k]) for k in seeds}
        tb = {k: min(t_lw[k], t_st[k]) for k in seeds}
        ratio = [tb[k] / ob[k] for k in seeds]
        L.append(f"| {s} | M{q + 1} | {np.median([o_lw[k] / o_m[k] for k in seeds]):.2f} | {np.median([o_st[k] / o_m[k] for k in seeds]):.2f} | "
                 f"{np.median([t_lw[k] / t_m[k] for k in seeds]):.2f} | {np.median([t_st[k] / t_m[k] for k in seeds]):.2f} | "
                 f"{np.median(ratio):.2f} | {sum(x > 1 for x in ratio)} of {len(ratio)} |")
        L.append(f"|  |  | measured ours {np.median([o_m[k] for k in seeds]):.3g} | | measured theirs {np.median([t_m[k] for k in seeds]):.3g} | | | |")
L.append(f"\nSign-tracking certificate below a measured value: {viol} cases")
open(os.path.join(R, "summary_real.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
