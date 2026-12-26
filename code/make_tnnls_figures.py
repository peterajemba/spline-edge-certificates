"""Fig. 1 of the TNNLS manuscript: certified over measured first and second
derivative, median, for both designs and both certificates, on the matched
function-fitting networks (two hidden layers) and the public data sets."""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "figures")
sc = [r for f in glob.glob(f"{R}/signcert/signcert_*.json") for r in json.load(open(f))]
rl = [r for f in glob.glob(f"{R}/real/real_*.json") for r in json.load(open(f)) if r["variant"] in ("rc+curv", "sw-id")]


def med_ratio(rows, key, q):
    return float(np.median([r[key][q] / r["measured"][q] for r in rows]))


groups = []
for noise, lab in ((0.0, "Fitting,\nno noise"), (0.05, "Fitting,\n5% noise")):
    g = {}
    for m in ("rc", "sw"):
        rows = [r for r in sc if r["model"] == m and r["depth"] == 2 and r["noise"] == noise]
        g[m] = [(med_ratio(rows, "layerwise", q), med_ratio(rows, "signtrack", q)) for q in (0, 1)]
    groups.append((lab, g))
for ds, lab in (("airfoil", "Airfoil"), ("concrete", "Concrete"), ("california", "Calif.\nhousing")):
    g = {}
    for v, m in (("rc+curv", "rc"), ("sw-id", "sw")):
        rows = [r for r in rl if r["dataset"] == ds and r["variant"] == v]
        g[m] = [(med_ratio(rows, "layerwise", q), med_ratio(rows, "signtrack", q)) for q in (0, 1)]
    groups.append((lab, g))

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
cols = {("rc", 0): "#9ecae1", ("rc", 1): "#2171b5", ("sw", 0): "#fdae6b", ("sw", 1): "#d94801"}
names = {("rc", 0): "Range-closed, layer-wise", ("rc", 1): "Range-closed, sign-tracking",
         ("sw", 0): "Sigmoid-wrapped, layer-wise", ("sw", 1): "Sigmoid-wrapped, sign-tracking"}
x = np.arange(len(groups))
wdt = 0.2
for q, ax in enumerate(axes):
    for k, (m, c) in enumerate((("rc", 0), ("rc", 1), ("sw", 0), ("sw", 1))):
        vals = [g[m][q][c] for _, g in groups]
        ax.bar(x + (k - 1.5) * wdt, vals, wdt, color=cols[(m, c)], label=names[(m, c)])
    ax.set_yscale("log")
    ax.axhline(1, color="0.3", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _ in groups])
    ax.set_ylabel(f"certified / measured, {'first' if q == 0 else 'second'} derivative")
    ax.grid(axis="y", which="major", lw=0.3, color="0.8")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, frameon=False, loc="upper center", ncol=2)
fig.tight_layout(rect=(0, 0, 1, 0.85))
fig.savefig(os.path.join(OUT, "fig1_certificates.pdf"))
fig.savefig(os.path.join(OUT, "fig1_certificates.png"), dpi=200)
print(json.dumps({lab: g for lab, g in groups}, indent=0))
