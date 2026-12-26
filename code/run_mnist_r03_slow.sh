#!/bin/bash
# E8d: range-closed network at pixel radius 0.3 with a slower schedule: 18,000 steps,
# clean for the first 10%, radius ramped from 10% to 70% of training. One seed (seed 0).
OUT=${1:-../results/mnist}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export L9_TRAIN_EPS=0.6 L9_TAG=_r03slow L9_RAMP_START=0.1 L9_RAMP_END=0.7
cd "$(dirname "$0")"
python3 -I exp_mnist.py rc-ibp "$OUT" 18000 0 58000 > "$OUT"/log_rc-ibp_0_r03slow.txt 2>&1
