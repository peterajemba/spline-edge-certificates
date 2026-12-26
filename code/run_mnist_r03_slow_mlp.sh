#!/bin/bash
# E8d baseline: the wide IBP MLP with the same slower schedule as run_mnist_r03_slow.sh, seed 0.
OUT=${1:-../results/mnist}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export L9_TRAIN_EPS=0.6 L9_TAG=_r03slow L9_RAMP_START=0.1 L9_RAMP_END=0.7
cd "$(dirname "$0")"
python3 -I exp_mnist.py mlp-ibp-wide "$OUT" 18000 0 58000 > "$OUT"/log_mlp-ibp-wide_0_r03slow.txt 2>&1
