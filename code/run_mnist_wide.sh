#!/bin/bash
# E8b: wider MLP baselines ([784, 200, 200, 10]) on MNIST, seeds 0-2.
OUT=${1:-../results/mnist}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
for s in 0 1 2; do for m in mlp-ibp-wide mlp-lip-wide; do
  python3 -I exp_mnist.py $m "$OUT" 6000 $s 58000 > "$OUT"/log_${m}_$s.txt 2>&1
done; done
