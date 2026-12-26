#!/bin/bash
# Runs E2 on all tasks, 4 at a time, single-threaded each.
OUT=${1:-../results/feynman}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
echo $TASKS | tr ' ' '\n' | xargs -P 3 -I{} sh -c "python3 -I exp_feynman.py {} $OUT 2000 3 > $OUT/log_{}.txt 2>&1"
