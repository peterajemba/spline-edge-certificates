#!/bin/bash
# E8c: train every MNIST family for the 0.3 pixel radius (0.6 in input units).
OUT=${1:-../results/mnist}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export L9_TRAIN_EPS=0.6,0.8 L9_LIP_SCALES=0.5,1 L9_TAG=_r03
cd "$(dirname "$0")"
printf "rc-ibp 0\nrc-ibp 1\nrc-ibp 2\nmlp-ibp 0\nmlp-ibp-wide 0\nmlp-lip 0\nmlp-lip-wide 0\nmlp-ibp 1\nmlp-ibp-wide 1\nmlp-lip 1\nmlp-lip-wide 1\nmlp-ibp 2\nmlp-ibp-wide 2\nmlp-lip 2\nmlp-lip-wide 2\n" | \
  xargs -P 4 -L 1 sh -c 'python3 -I exp_mnist.py $0 '"$OUT"' 6000 $1 58000 > '"$OUT"'/log_$0_$1_r03.txt 2>&1'
