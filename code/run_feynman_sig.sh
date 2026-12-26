#!/bin/bash
# E2b: sigmoid-wrapped KAN baseline (Southworth et al.) on the same tasks, seeds and data.
OUT=${1:-../results/feynman_sig}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export L9_SIG_LR=3e-2   # chosen on the three pilot tasks, as for the other families
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
echo $TASKS | tr ' ' '\n' | xargs -P 3 -I{} sh -c "python3 -I exp_feynman.py {} $OUT 2000 3 sig,sig+curv _sig > $OUT/log_{}.txt 2>&1"
