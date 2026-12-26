"""Summary of E7 (results/robust/robust_*.json): mean over seeds."""
import json, glob, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
for f in sorted(glob.glob(os.path.join(R, "robust", "robust_*.json"))):
    rows = json.load(open(f))
    ds = rows[0]["dataset"]
    eps = list(rows[0]["cert_acc"].keys())
    print(f"### {ds} ({len(set(r['seed'] for r in rows))} seeds)\n")
    print("| Model | params | clean | " + " | ".join(f"certified {e}" for e in eps) + " | "
          + " | ".join(f"PGD {e}" for e in eps) + " | median L | mu |")
    print("|" + "---|" * (4 + 2 * len(eps) + 1))
    for m in dict.fromkeys(r["model"] for r in rows):
        xs = [r for r in rows if r["model"] == m]
        c = " | ".join(f"{np.mean([r['cert_acc'][e] for r in xs]):.3f}" for e in eps)
        a = " | ".join(f"{np.mean([r['pgd_acc'][e] for r in xs]):.3f}" for e in eps)
        print(f"| {m} | {xs[0]['params']} | {np.mean([r['clean_acc'] for r in xs]):.3f} | {c} | {a} | "
              f"{np.median([r['L_max'] for r in xs]):.3g} | {', '.join(str(r['mu']) for r in xs)} |")
    print()
    print(f"- certified points broken by PGD (all models, seeds, eps): {sum(r['cert_broken_by_pgd'] for r in rows)}")
    print(f"- largest measured gradient / certified bound at a test point: {max(r['max_grad_over_bound'] for r in rows):.4f}")
    for m in dict.fromkeys(r["model"] for r in rows):
        xs = [r for r in rows if r["model"] == m]
        print(f"  - {m}: {max(r['max_grad_over_bound'] for r in xs):.4f}")
    print()
