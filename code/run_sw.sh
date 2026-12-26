#!/bin/bash
# E2c: sigmoid-wrapped KAN in the published setup of Southworth et al. (sw.py),
# same 12 tasks, seeds and data as E2. Learning rate 3e-3 picked on validation
# error of the three pilot tasks (toy_xy, I.6.2, toy_expsin), as for every family.
OUT=${1:-../results/feynman_sw}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
echo $TASKS | tr ' ' '\n' | xargs -P 4 -I{} sh -c "python3 -I exp_sw.py {} $OUT 3 3e-3 > $OUT/log_{}.txt 2>&1"
echo done > $OUT/DONE
