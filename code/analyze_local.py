"""Summary of E6 (results/local/local_*.json): bound / measured ratios of the
global (Theorem 2 / Remark 1), interval-only, node-wise and node-wise + cells
certificates, for RC+curv and sigmoid KAN+curv."""
import json, glob, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
rows = []
for f in sorted(glob.glob(os.path.join(R, "local", "local_*.json"))):
    rows += json.load(open(f))
print(f"{len(rows)} runs, {len(set(r['task'] for r in rows))} tasks\n")
repro = max(abs(r["test_rmse"] - r["test_rmse_orig"]) for r in rows)
print(f"largest difference from the original run's test RMSE: {repro:.2e}\n")


def kinds(r):
    K = str(r["Kmax"])
    return {"global": r["global_M"], "interval, cells": r["local_M"][K],
            "node-wise": r["node_noprop_M"], "node-wise + interval": r["node_M"]["1"],
            "node-wise + interval + cells": r["node_M"][K]}


print("| Variant | Certificate | order | runs | below measured | median ratio | min ratio |")
print("|---|---|---|---|---|---|---|")
for v in ("rc+curv", "sig+curv"):
    vr = [r for r in rows if r["variant"] == v]
    for name in kinds(vr[0]):
        for q in (1, 2, 3):
            pr = [(kinds(r)[name][q - 1], r[f"meas_M{q}"]) for r in vr if r.get(f"meas_M{q}") is not None]
            rat = np.array([b / m for b, m in pr])
            bad = int(np.sum(rat < 1))
            print(f"| {v} | {name} | {q} | {len(rat)} | {bad} | {np.median(rat):.1f} | {rat.min():.2f} |")
print()
viol = sum(r["cell_viol_M1"] + r["cell_viol_M2"] for r in rows)
print(f"per-cell checks (orders 1 and 2, 2,300 points per run): {viol} violations\n")

print("Tightening of the best certificate over the global one (median over runs):")
for v in ("rc+curv", "sig+curv"):
    vr = [r for r in rows if r["variant"] == v]
    for q in (1, 2, 3):
        f = [r["global_M"][q - 1] / kinds(r)["node-wise + interval + cells"][q - 1] for r in vr]
        print(f"- {v}, order {q}: {np.median(f):.2f}x (range {min(f):.2f} to {max(f):.2f})")
print()
print("Sigmoid / RC best certificate, same task, noise and seed (median):")
for q in (1, 2, 3):
    rat = []
    for r in rows:
        if r["variant"] != "sig+curv":
            continue
        o = [x for x in rows if x["variant"] == "rc+curv" and x["task"] == r["task"]
             and x["noise"] == r["noise"] and x["seed"] == r["seed"]][0]
        rat.append(kinds(r)["node-wise + interval + cells"][q - 1] / kinds(o)["node-wise + interval + cells"][q - 1])
    print(f"- order {q}: {np.median(rat):.2f} (range {min(rat):.2f} to {max(rat):.2f})")
