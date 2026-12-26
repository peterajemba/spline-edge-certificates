#!/bin/bash
# E2d: matched depth and size. (a) Southworth et al.'s recipe without the input
# map at two hidden layers of width 8 (about the parameters of our network);
# (b) our range-closed network with the curvature penalty at three hidden layers
# of width 8 (about the parameters of their three-layer network). Same tasks,
# seeds, data, learning rates and weight grids as before.
OUT=${1:-../results/matched}
mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
cd "$(dirname "$0")"
TASKS="I.12.11 toy_4d I.50.26 I.37.4 I.27.6 I.47.23 I.10.7 I.6.2 I.6.2a toy_expsin toy_xy toy_bessel"
{ for t in $TASKS; do echo "sw $t"; echo "rc $t"; done; } | xargs -P 4 -n 2 sh -c '
if [ "$0" = sw ]; then
  L9_SW_INPUT=identity L9_SW_DEPTH=2 L9_SW_TAG=_id_d2 python3 -I exp_sw.py $1 '"$OUT"' 3 3e-3 1e-5,3e-5,1e-4,3e-4,1e-3 > '"$OUT"'/log_sw_$1.txt 2>&1
else
  L9_DEPTH=3 python3 -I exp_feynman.py $1 '"$OUT"' 2000 3 rc+curv _rc_d3 > '"$OUT"'/log_rc_$1.txt 2>&1
fi'
echo done > $OUT/DONE
