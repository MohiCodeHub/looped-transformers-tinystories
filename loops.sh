#!/usr/bin/env bash
# Looped-transformer experiments (7.5M unique params: d_model 256, 8 layers, 8 heads).
# Usage: bash loops.sh RUN [RUN ...]   runs the named experiments one after another ("lane").
# Restartable: finished runs are skipped, unfinished ones resume from their last save point.
#
# Epoch = 485.9M train tokens = 14,830 steps of 32,768 tokens.
# The original s7 run is 40,000 steps = 2.70 epochs (cosine LR 1e-3 -> 1e-4 over 40k steps).
#   scratch_k2/k4 : from random init, 54,830 steps = 3.70 epochs = 40k + 1 epoch, so they see
#                   exactly as many tokens as the converted models do in total.
#   conv_k2/k4    : s7's final weights (ckpt_step40000.pt) run with 2 / 4 loops, +1 epoch.
#   cont_k1       : s7's final weights, no looping, +1 epoch (control).
# Continued runs: fresh AdamW state, 500-step warmup to 3e-4 (30% of s7's peak), cosine to 3e-5.
set -euo pipefail
cd "$(dirname "$0")"

EPOCH=14830
S7=runs/s7/ckpt_step40000.pt
ARCH="D_MODEL=256 N_LAYER=8 N_HEAD=8"

run() {
  local name=$1; shift
  if [ -f runs/$name/DONE ]; then echo "skip $name (done)"; return; fi
  echo "===== $name ($(date -u +%H:%M:%S) UTC) ====="
  env OUT_DIR=runs/$name $ARCH "$@" python train.py
  echo "===== $name finished ($(date -u +%H:%M:%S) UTC) ====="
}

scratch() {   # name n_loop
  run $1 N_LOOP=$2 LR=1e-3 MAX_ITERS=$((40000 + EPOCH)) EVAL_INTERVAL=500 SNAPSHOT_INTERVAL=10000
}
continued() { # name n_loop
  run $1 INIT_CKPT=$S7 N_LOOP=$2 LR=3e-4 MIN_LR=3e-5 WARMUP_ITERS=500 \
      MAX_ITERS=$EPOCH EVAL_INTERVAL=250 SNAPSHOT_INTERVAL=2500
}

for r in "$@"; do
  case $r in
    scratch_k2) scratch scratch_k2 2 ;;
    scratch_k4) scratch scratch_k4 4 ;;
    conv_k2)    continued conv_k2 2 ;;
    conv_k4)    continued conv_k4 4 ;;
    cont_k1)    continued cont_k1 1 ;;
    *) echo "unknown run $r"; exit 1 ;;
  esac
done
echo "LANE DONE: $*"
