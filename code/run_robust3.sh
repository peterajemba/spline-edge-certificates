#!/bin/bash
# E7c: interval-bound training of the range-closed network, both datasets, seeds 0-2.
OUT=${1:-../results/robust3}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
printf "digits 0\ndigits 1\ndigits 2\nbreast_cancer 0\nbreast_cancer 1\nbreast_cancer 2\n" | \
  xargs -P 4 -L 1 sh -c 'python3 -I exp_robust3.py $0 '"$OUT"' 2000 $1 > '"$OUT"'/log_$0_$1.txt 2>&1'
