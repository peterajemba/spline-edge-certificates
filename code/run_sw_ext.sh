#!/bin/bash
# E2c extension: the smallest weight of the main grid
# (1e-4) won in 50 of 72 runs, so, as Southworth et al. do when the best weight lies at
# an end of the grid, the grid is extended by 3e-5 and 1e-5. analyze_sw.py keeps,
# per run, the weight with the best validation RMSE over both grids.
OUT=${1:-../results/feynman_sw}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
echo $TASKS | tr ' ' '\n' | xargs -P 4 -I{} sh -c "L9_SW_NOISE=0,0.05 L9_SW_TAG=_ext python3 -I exp_sw.py {} $OUT 3 3e-3 3e-5,1e-5 > $OUT/logext_{}.txt 2>&1"
echo done > $OUT/DONE_EXT
