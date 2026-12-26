#!/bin/bash
# E2c ablation: the same recipe without the empirical-CDF input map (our inputs
# are already uniform on [-1, 1]), over the merged weight grid of E2c.
OUT=${1:-../results/feynman_sw_id}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
echo $TASKS | tr ' ' '\n' | xargs -P 4 -I{} sh -c "L9_SW_INPUT=identity L9_SW_TAG=_id python3 -I exp_sw.py {} $OUT 3 3e-3 1e-5,3e-5,1e-4,3e-4,1e-3 > $OUT/log_{}.txt 2>&1"
echo done > $OUT/DONE
