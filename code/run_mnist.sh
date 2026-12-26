#!/bin/bash
# E8: certified robustness on MNIST, three families, seeds 0-2, 58,000 training images, 6,000 steps.
OUT=${1:-../results/mnist}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
printf "rc-ibp 0\nrc-ibp 1\nrc-ibp 2\nmlp-ibp 0\nmlp-lip 0\nmlp-ibp 1\nmlp-lip 1\nmlp-ibp 2\nmlp-lip 2\n" | \
  xargs -P 4 -L 1 sh -c 'python3 -I exp_mnist.py $0 '"$OUT"' 6000 $1 58000 > '"$OUT"'/log_$0_$1.txt 2>&1'
