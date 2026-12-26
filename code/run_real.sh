#!/bin/bash
# E3: real regression data sets, five seeds (exp_real.py).
OUT=${1:-../results/real}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
{ for s in 0 1 2 3 4; do for n in california concrete airfoil; do echo "$n $s"; done; done; } | xargs -P 4 -n 2 sh -c 'python3 -I exp_real.py $0 $1 '"$OUT"' > '"$OUT"'/log_$0_$1.txt 2>&1'
echo done > $OUT/DONE
