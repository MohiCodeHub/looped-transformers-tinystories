#!/usr/bin/env bash
# Throughput benchmark: is running jobs side by side faster overall than one at a time?
# Runs 400 steps of the 2-loop model, alone and with 2 / 3 copies at once; prints tok/s.
set -uo pipefail
cd "$(dirname "$0")"
b() {   # n_copies
  rm -rf bench; pids=()
  for i in $(seq 1 $1); do
    OUT_DIR=bench/$i D_MODEL=256 N_LAYER=8 N_HEAD=8 N_LOOP=2 MAX_ITERS=400 EVAL_INTERVAL=100000 \
      python train.py > bench_$1_$i.log 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  total=0
  for i in $(seq 1 $1); do
    t=$(grep "^iter 300" bench_$1_$i.log | sed 's/.*| \([0-9]*\)k tok\/s/\1/')
    echo "  copies=$1 job $i: ${t}k tok/s"; total=$((total + t))
  done
  echo "BENCH copies=$1 total=${total}k tok/s"
}
b 1; b 2; b 3
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
rm -rf bench
echo "BENCH DONE"
