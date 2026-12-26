"""Summarize E8 (MNIST). For each family and radius, pick the hyperparameter
with the best validation certified accuracy at that radius (per seed), then
report test certified accuracy, PGD accuracy and clean accuracy, mean (sd)
over seeds. Usage: python3 -I analyze_mnist.py [RESULTS_DIR]"""
import sys, os, json, glob
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "mnist")
recs = []
for f in glob.glob(os.path.join(R, "mnist_*.json")):
    if "_r03slow" in f:   # E8d slower-schedule retry, reported separately below
        continue
    recs += json.load(open(f))
EPS = ["0.05", "0.1", "0.2", "0.4", "0.6"]
fams = ["rc-ibp", "mlp-ibp", "mlp-lip", "mlp-ibp-wide", "mlp-lip-wide"]
lines = ["# E8 MNIST certified robustness", "",
         "eps in [-1,1] units (pixel units = eps/2). Cells: test certified accuracy, mean (sd) over seeds; per-radius validation pick.", "",
         "| Model | params | seeds | " + " | ".join(f"cert {e}" for e in EPS) + " |", "|" + "---|" * (3 + len(EPS))]
detail = ["", "| Model | eps | picked hyper per seed | clean | PGD |", "|---|---|---|---|---|"]
for fam in fams:
    rs = [r for r in recs if r["model"] == fam]
    if not rs:
        continue
    seeds = sorted({r["seed"] for r in rs})
    cells = []
    for e in EPS:
        vals, picks, cl, pg = [], [], [], []
        for s in seeds:
            cand = [r for r in rs if r["seed"] == s]
            b = max(cand, key=lambda r: r["val_cert"][e])
            vals.append(b["test_cert"][e]); picks.append(b["hyper"]); cl.append(b["test_clean"]); pg.append(b["test_pgd"][e])
        cells.append(f"{np.mean(vals):.3f} ({np.std(vals):.3f})")
        detail.append(f"| {fam} | {e} | {picks} | {np.mean(cl):.3f} | {np.mean(pg):.3f} |")
    lines.append(f"| {fam} | {rs[0]['params']} | {len(seeds)} | " + " | ".join(cells) + " |")
lines += detail
lines += ["", f"Runs: {len(recs)}. Certified points broken by PGD: {sum(r['cert_broken_by_pgd'] for r in recs)}. "
          f"Max gradient/bound (500 test pts): {max([r.get('max_grad_over_bound', 0) for r in recs] or [0]):.4f}."]
best_clean = {fam: max([r['test_clean'] for r in recs if r['model'] == fam] or [0]) for fam in fams}
lines.append("Best clean test accuracy over settings: " + ", ".join(f"{k} {v:.3f}" for k, v in best_clean.items()))
open(os.path.join(R, "summary_mnist.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------- checks and radius 0.3 notes
extra = ["", "## Checks", ""]
bc = os.path.join(R, "bounds_check.json")
if os.path.exists(bc):
    b = json.load(open(bc))
    extra.append("Interval-bound soundness (check_mnist_bounds.py): two briefly trained range-closed networks, 200 test images, "
                 "200 sampled points per eps-ball (half at corners), 5 radii: smallest gap between sampled margin and its lower bound = "
                 f"{min(b.values()):.4f} (no violation if >= 0).")
ac = os.path.join(R, "attack_check.json")
if os.path.exists(ac):
    a = json.load(open(ac))
    extra += ["", "Attack strength (attack_check_mnist.py): range-closed network retrained at train eps 0.2 (input units), seed 0, first 1,000 test images.", "",
              "| eps | clean | PGD-20 CE | PGD-200 margin x5 | PGD-200 margin big step | transfer from IBP wide MLP | all attacks | certified (interval only) | certified but broken |",
              "|---|---|---|---|---|---|---|---|---|"]
    for e, r in a.items():
        extra.append(f"| {e} | {r['clean']:.3f} | {r['pgd20_ce']:.3f} | {r['pgd200_margin_5restarts']:.3f} | {r['pgd200_margin_bigstep']:.3f} | "
                     f"{r['transfer_from_mlp']:.3f} | {r['all_attacks']:.3f} | {r['certified_interval']:.3f} | {r['certified_but_broken']} |")
extra += ["", "## Radius 0.3 runs (run_mnist_r03.sh, files *_r03.json)",
          "Train radii 0.6 and 0.8 in input units (0.3 and 0.4 pixel units) for interval-trained families, scales 0.5 and 1 for 1-Lipschitz ones; they are candidates in the picks above. "
          "The range-closed 0.8 setting was lost when the machine restarted and was not rerun, since the 0.6 setting already failed to train.", "",
          "| Model | train hyper | runs | clean | cert 0.6 | PGD 0.6 |", "|---|---|---|---|---|---|"]
for fam in fams:
    rs = [r for f in glob.glob(os.path.join(R, f"mnist_{fam}_seed*_r03.json")) for r in json.load(open(f))]
    for hv in sorted({r["hyper"] for r in rs}):
        sel = [r for r in rs if r["hyper"] == hv]
        extra.append(f"| {fam} | {hv} | {len(sel)} | {np.mean([r['test_clean'] for r in sel]):.3f} | "
                     f"{np.mean([r['test_cert']['0.6'] for r in sel]):.3f} | {np.mean([r['test_pgd']['0.6'] for r in sel]):.3f} |")
extra += ["", "Published, for comparison (convolutional networks, long training): Gowal et al., ICCV 2019, Table 4, IBP verified error 8.05% at 0.3 pixel "
          "(clean error 1.66%); Zhang et al., ICLR 2020 (CROWN-IBP), 7.02% verified error at 0.3."]
open(os.path.join(R, "summary_mnist.md"), "a").write("\n".join(extra) + "\n")
print("\n".join(extra))

slow = [(f, r) for f in sorted(glob.glob(os.path.join(R, "mnist_*_r03slow.json"))) for r in json.load(open(f))]
if slow:
    lines2 = ["", "## Slower-schedule retry at radius 0.3 (E8d, run_mnist_r03_slow.sh and run_mnist_r03_slow_mlp.sh, seed 0)",
              "18,000 steps; clean loss for the first 10%, radius ramped from 10% to 70%; train radius 0.6 (input units).", "",
              "| Model | clean | cert 0.025 | cert 0.05 | cert 0.1 | cert 0.2 | cert 0.3 | PGD 0.3 | train secs |", "|---|---|---|---|---|---|---|---|---|"]
    for f, r in slow:
        c = r["test_cert"]
        lines2.append(f"| {r['model']} | {r['test_clean']:.3f} | {c['0.05']:.3f} | {c['0.1']:.3f} | {c['0.2']:.3f} | {c['0.4']:.3f} | {c['0.6']:.3f} | {r['test_pgd']['0.6']:.3f} | {r['train_secs']:.0f} |")
    open(os.path.join(R, "summary_mnist.md"), "a").write("\n".join(lines2) + "\n")
    print("\n".join(lines2))
