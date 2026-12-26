#!/bin/bash
# E2e: split the certificate's looseness into stages (decomp.py) for the E2d pairs.
OUT=${1:-../results/decomp}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
echo $TASKS | tr ' ' '\n' | xargs -P 4 -I{} sh -c "python3 -I decomp.py {} $OUT > $OUT/log_{}.txt 2>&1"
echo done > $OUT/DONE
