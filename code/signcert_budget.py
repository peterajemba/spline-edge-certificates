"""E2f check: does a 4x larger box budget change the sign-tracking certificate?
Usage: python3 -I signcert_budget.py BUDGET  (seed 0, both noise levels, both depths, saved params)"""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import signcert as sc
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "signcert")
budget = int(sys.argv[1])
task = sys.argv[2]
rows = [r for r in json.load(open(f"{R}/signcert_{task}.json")) if r["seed"] == 0]
out = []
for r in rows:
    z = np.load(f"{R}/params/{r['task']}_{r['model']}{r['depth']}_n{r['noise']}_s{r['seed']}.npz")
    arrs = [z[f"arr_{i}"] for i in range(len([k for k in z.files if k.startswith('arr_')]))]
    if r["model"] == "sw":
        net = sc.Net(arrs, [np.ones(C.shape[:2]) for C in arrs], int(z["G"]), 2, sig=True)
    else:
        L = len(arrs) // 2
        net = sc.Net(arrs[:L], arrs[L:], 10, 3, sig=False, scale=float(np.max(np.abs(z["alpha"]))))
    s = [sc.certify(net, r["d"], q, budget)[0] for q in (0, 1)]
    out.append(dict(task=r["task"], model=r["model"], depth=r["depth"], noise=r["noise"], small=r["signtrack"], large=s))
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open(f"{R}/budget_{task}.json", "w"))
