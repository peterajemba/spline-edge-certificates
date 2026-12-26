#!/bin/bash
# RecurJac-style comparison (exp_recurjac.py) on the E2d networks and the E3 networks.
OUT=${1:-../results/recurjac}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export OUT
cd "$(dirname "$0")"
{ for t in I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel; do echo "feynman $t"; done
  for s in 0 1 2 3 4; do for n in california concrete airfoil; do echo "real $n $s"; done; done; } | \
  xargs -P 4 -L 1 sh -c 'python3 -I exp_recurjac.py "$0" "$@" "$OUT" > "$OUT/log_$0_$1$2.txt" 2>&1'
echo done > $OUT/DONE
