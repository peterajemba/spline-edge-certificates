"""Summary of E7b (results/robust2/robust2_*.json). For each family, seed and
radius eps, pick the hyperparameter with the best validation certified
accuracy at eps (ties: better validation clean accuracy), then report that
pick's test certified accuracy, clean accuracy and PGD accuracy. Mean over
seeds."""
import json, glob, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
rows = []
for f in sorted(glob.glob(os.path.join(R, "robust2", "robust2_*.json"))) + \
        sorted(glob.glob(os.path.join(R, "robust3", "robust3_*.json"))):
    rows += json.load(open(f))
FAM = ["rc-ibp", "rc+cert", "sig+cert", "mlp+cert", "mlp-ibp", "mlp-lip"]
for ds in sorted(set(r["dataset"] for r in rows)):
    D = [r for r in rows if r["dataset"] == ds]
    eps = list(D[0]["test_cert"].keys())
    seeds = sorted(set(r["seed"] for r in D))
    print(f"### {ds} ({len(seeds)} seeds; hyperparameter picked per radius on validation)\n")
    print("| Model | " + " | ".join(f"eps {e}: certified / clean / PGD" for e in eps) + " |")
    print("|---|" + "---|" * len(eps))
    for fam in FAM:
        cells = []
        for e in eps:
            c, cl, pg, hy = [], [], [], []
            for s in seeds:
                xs = [r for r in D if r["model"] == fam and r["seed"] == s]
                if not xs:
                    continue
                b = max(xs, key=lambda r: (r["val_cert"][e], r["val_clean"]))
                c.append(b["test_cert"][e]); cl.append(b["test_clean"]); pg.append(b["test_pgd"][e]); hy.append(b["hyper"])
            cells.append(f"{np.mean(c):.3f} / {np.mean(cl):.3f} / {np.mean(pg):.3f}" if c else "n/a")
        print(f"| {fam} | " + " | ".join(cells) + " |")
    print()
    print("Best clean accuracy (picked on validation clean accuracy):")
    for fam in FAM:
        v = []
        for s in seeds:
            xs = [r for r in D if r["model"] == fam and r["seed"] == s]
            if xs:
                v.append(max(xs, key=lambda r: r["val_clean"])["test_clean"])
        if v:
            print(f"- {fam}: {np.mean(v):.3f}")
    print()
    print(f"- certified points broken by PGD (every run, every radius): {sum(r['cert_broken_by_pgd'] for r in D)}")
    g = [r["max_grad_over_bound"] for r in D if "max_grad_over_bound" in r]
    print(f"- largest measured gradient / certified bound at a test point: {max(g):.4f} over {len(g)} runs\n")
