#!/usr/bin/env bash
# Dense comparison baselines for the looped-transformer experiment, restartable. Safe to re-run after a Pod stop: every step skips
# work that is already finished, and training resumes from its last resume point.
#
#   data prep -> pretrain 4 baseline sizes (snapshots every 10k)
#
# Keep this folder on a network volume (/workspace) so results survive Pod stops.
set -euo pipefail
cd "$(dirname "$0")"

pip install -q -r requirements.txt

# 1. Data
[ -f data/PREPARED ] || python prepare.py

# 2. Dense comparison baselines
#        name  d_model n_layer n_head  lr     (~params)
run() {
  if [ -f runs/$1/DONE ]; then echo "skip $1 (done)"; return; fi
  echo "===== pretrain $1 ====="
  OUT_DIR=runs/$1 D_MODEL=$2 N_LAYER=$3 N_HEAD=$4 LR=$5 python train.py
}
run s7   256  8  8  1e-3   # ~7.5M
run s16  384  8  6  8e-4   # ~16M
run s28  512  8  8  6e-4   # ~28M
run s40  512 12  8  5e-4   # ~40M

echo "BASELINES DONE"
