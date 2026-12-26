#!/bin/bash
# E2f: sign-tracking certificate on the E2d matched pairs (exp_signcert.py).
OUT=${1:-../results/signcert}
BUDGET=${2:-16384}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
echo $TASKS | tr ' ' '\n' | xargs -P 4 -I{} sh -c "python3 -I exp_signcert.py {} $OUT $BUDGET > $OUT/log_{}.txt 2>&1"
echo done > $OUT/DONE
