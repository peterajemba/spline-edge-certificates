# Line 9: range-closed spline networks (private research code)

Private working code for the draft IEEE TNNLS paper "Range-closed spline networks:
smoothness, grid-stable generalization and structured spline shape models".
Nothing here has been submitted, posted or shared. Public knowledge and public or
synthetic data only; nothing from any employer's work.

## Layout
- `code/splines.py`: B-spline and periodic B-spline bases, range-closed (`rc`), KAN-style (`kan`) and MLP models, certified derivative bounds (Lemma 2, Lemma 3, Theorem 2), measured derivative norms, curvature penalty, Zhang and Zhou's complexity measure as they define it (`zhang_zhou_exact`) and an earlier variant (`zhang_zhou_measure`).
- `code/common.py`: benchmark functions (Feynman-style equations with input ranges chosen here; toy functions from Liu et al. 2024) and the training loop (Adam, cosine schedule, projection for `rc`).
- `code/exp_feynman.py`, `run_feynman.sh`: E2 function fitting (12 tasks x 2 noise levels x 3 seeds x 5 variants).
- `code/exp_grid.py`: E4 grid sweep (G = 5, 10, 20, 40); optional 5th argument `sig` runs the sigmoid-wrapped baseline.
- `code/local_bounds.py`, `code/exp_local.py`, `code/run_local.sh`, `code/analyze_local.py`: E6 tighter certificates (node-wise, Theorem 2b; intervals and cells, Remark 2) on 144 retrained networks; summary in `results/local/summary_local.md`.
- `code/exp_robust.py`, `code/analyze_robust.py`: E7 certified l_inf robustness on scikit-learn's bundled digits and breast cancer data (training with the certificate as a penalty); summary in `results/robust/summary_robust.md`.
- `code/exp_robust2.py`, `code/run_robust2.sh`, `code/analyze_robust2.py`: E7b the same robustness test with interval-bound (IBP) and 1-Lipschitz MLP baselines and finer grids; summary in `results/robust2/summary_robust2.md` (supersedes `results/robust` for the draft's Table 7).
- `code/exp_robust3.py`, `code/run_robust3.sh`: E7c interval-bound training and certification of the range-closed network (results in `results/robust3/`, summarized with E7b by `analyze_robust2.py`).
- `code/run_feynman_sig.sh`: the sigmoid-wrapped KAN baseline (model `sig` in `splines.py`, in the style of Southworth et al., arXiv 2612.35972) on the same tasks and seeds.
- `code/analyze.py`: writes `results/summary.md` from the JSON results.

## Environment
Python 3, JAX 0.12 (CPU), optax, numpy, scipy (installed from PyPI). PyTorch was not
reachable from this workspace, so everything is in JAX. Runs are CPU-only.

## Reproduce
```
bash code/run_feynman.sh results/feynman
python3 -I code/exp_grid.py toy_expsin results/grid 2000 3
python3 -I code/exp_grid.py I.6.2 results/grid 2000 3
# certified robustness (Section 7.7; needs scikit-learn)
python3 -I code/exp_robust.py digits results/robust 2000 3
python3 -I code/exp_robust.py breast_cancer results/robust 2000 3
python3 -I code/analyze_robust.py results > results/robust/summary_robust.md
# stronger baselines for Section 7.7
bash code/run_robust2.sh results/robust2
python3 -I code/analyze_robust2.py results > results/robust2/summary_robust2.md
bash code/run_robust3.sh results/robust3
python3 -I code/analyze_robust2.py results > results/robust2/summary_robust2.md
# tighter certificates (Section 7.6 of the draft)
bash code/run_local.sh results/local
python3 -I code/analyze_local.py results > results/local/summary_local.md
# sigmoid-wrapped KAN baseline (Section 7.5 of the draft)
bash code/run_feynman_sig.sh results/feynman_sig
L9_SIG_LR=3e-2 python3 -I code/exp_grid.py toy_expsin results/grid 2000 3 sig
L9_SIG_LR=3e-2 python3 -I code/exp_grid.py I.6.2 results/grid 2000 3 sig
python3 -I code/analyze.py results
```

## Notes
- Learning rates were picked once per model family on validation error of three pilot tasks (toy_xy, I.6.2, toy_expsin); penalty strengths are picked per run on validation error from {1e-6, 1e-4}.
- Noise is added to training and validation targets; test error is against the noiseless function.
- Measured derivative norms are maxima over 300 test points of exact l-infinity operator norms (vertex enumeration), so they are lower bounds on the true suprema; certified bounds must exceed them.

## Draft paper
Private Claude Doc: https://claude.ai/artifact/DMoGyovojhKVCdfuPLoq1U (no Word copy). Results summary: `results/summary.md`.

## E8: certified robustness on MNIST (Section 7.8)
Data: MNIST from OpenML (mnist_784), cached as data/mnist.npz (needs openml.org and www.openml.org reachable to fetch).
- code/exp_mnist.py MODEL OUTDIR [steps] [seed] [n_train]: rc-ibp, mlp-ibp, mlp-lip, mlp-ibp-wide, mlp-lip-wide.
- bash code/run_mnist.sh and bash code/run_mnist_wide.sh (three seeds, 58,000 training images, 6,000 steps).
- python3 -I code/analyze_mnist.py -> results/mnist/summary_mnist.md.
- python3 -I code/check_mnist_bounds.py results/mnist/bounds_check.json (interval-bound soundness on sampled points).
- python3 -I code/attack_check_mnist.py results/mnist/attack_check.json (stronger attacks on one retrained network).
Run time: about 35 minutes per range-closed setting on one CPU core; seconds for the MLPs.

## E2c: sigmoid-wrapped KAN in Southworth et al.'s published setup (Dec 25, 2026)
- code/sw.py (their recipe: p = 2, no base branch, [d, 8, 8, 8, 1] with a sigmoid after each hidden layer,
  ECDF input map, N(0, s^2/(F beta)) + one LSUV pass, mean-over-edges curvature penalty, grids 3-6-12 with
  exact knot insertion, WSD schedule with stall tests, best-validation state), code/exp_sw.py,
  code/run_sw.sh (weights 1e-4..1e-2), code/run_sw_ext.sh (3e-5, 1e-5), code/run_sw_id.sh (no input map).
- Learning rate 3e-3 picked on the pilot tasks. Analysis: code/analyze_sw.py -> results/feynman_sw/summary_sw.md.
- Result: as published, worse than RC+curv here (geo-mean RMSE vs KAN 1.49 / 0.392 against 0.553 / 0.240);
  without the input map 0.285 / 0.234 (ahead of RC+curv on 11/12 noiseless, 8/12 noisy). Certificates held in
  all 288 checks but were 5.9x (M1) and 27x (M2) looser per task at the median under noise.

## E2d: equal depth and parameter count (Dec 26)
`code/run_matched.sh` runs Southworth et al.'s recipe without the input map at two hidden layers (`L9_SW_DEPTH=2`) and our penalized range-closed network at three (`L9_DEPTH=3`), so each pair matches in depth and in parameters within 2. Results in `results/matched`; `code/analyze_sw.py` adds them to `results/feynman_sw/summary_sw.md`. Accuracy pattern unchanged (theirs about 2x more accurate without noise, level under noise); their certificates are 1.9-2.7x looser at two layers and 4.0-6.7x at three under noise (3.2-6.7x and 9.7-44x without noise); all 288 checks held.

## E2e: where the certificate's looseness comes from (Dec 26)
`code/run_decomp.sh` retrains the E2d networks at their chosen penalty weights (`code/decomp.py`; all 288 recorded certificates reproduced) and rebuilds each certificate in stages, swapping one worst case at a time for what the network reaches on the test points. `code/analyze_decomp.py` writes `results/decomp/summary_decomp.md`. The sigmoid's worst slope costs nothing (reached in all 360 hidden layers); almost all of the gap between their recipe and ours is hidden-node contributions cancelling through the layers.

## E2f: sign-tracking certificate (Dec 26)
`code/signcert.py` certifies M1 and M2 by interval arithmetic (with signs) on value, gradient and Hessian over boxes of [-1, 1]^d, refined by branch and bound; it works for range-closed and sigmoid-wrapped networks. `code/test_signcert.py` checks soundness; `code/run_signcert.sh` runs it on the E2d networks (`code/exp_signcert.py`, parameters saved in `results/signcert/params`), `code/signcert_budget.py` checks a 4x box budget, and `code/analyze_signcert.py` writes `results/signcert/summary_signcert.md`. Result: with each design's best certificate, ours and their recipe are level under noise at two hidden layers; ours is 1.6-1.8x tighter without noise and 1.5-5x at three hidden layers.

## E3: public regression data (Dec 26)
`code/realdata.py` loads airfoil self-noise, concrete strength and California housing (OpenML-CTR23 versions 44957, 44959, 44977, saved in `data/openml`; CC BY 4.0 / public). `code/run_real.sh` runs `code/exp_real.py` for 5 seeds: range-closed + curvature penalty, Southworth et al.'s recipe with and without its input map, penalized KAN and MLP; layer-wise and sign-tracking certificates for the two certifiable designs. `code/analyze_real.py` writes `results/real/summary_real.md`. Spline networks within ~10% of each other, all ahead of the MLP; every certificate held; ours tighter by 1.0-1.8x at the median.

## E2g/E3b: RecurJac-style comparison (Dec 26)
`signcert.certify_backward` is RecurJac's backward recursion (Zhang, Zhang and Hsieh, AAAI 2019) adapted to spline edges, first derivative only. `code/run_recurjac.sh` runs `code/exp_recurjac.py` on the 288 E2d networks (saved params) and 30 retrained E3 networks (params saved in `results/recurjac/params`). Never meaningfully tighter than the forward certificate: ours median 1.003 (matched) and 1.002 (public data); theirs 1.13-1.22 and 1.07. All bounds held; `test_signcert.py` adds 240 random-box checks.

## TNNLS package (Dec 26)
TNNLS-package/ and line9-TNNLS-package.zip: manuscript (8 pages, IEEEtran), supplement, abstract, cover letter, README with Peter's checklist, code and results. Fig. 1 from code/make_tnnls_figures.py. Nothing submitted.
