#!/usr/bin/env bash
# The whole project, restartable. Safe to re-run after a Pod stop: every step skips
# work that is already finished, and training resumes from its last resume point.
#
#   data prep -> pretrain 4 sizes (snapshots every 10k) -> SFT each size -> eval stories
#
# Keep this folder on a network volume (/workspace) so results survive Pod stops.
set -euo pipefail
cd "$(dirname "$0")"

pip install -q -r requirements.txt

# 1. Data
[ -f data/PREPARED ] || python prepare.py

# 2. Pretraining sweep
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

# 3. SFT on each size
for r in s7 s16 s28 s40; do
  if [ -f runs/$r/sft.pt ]; then echo "skip SFT $r (done)"; continue; fi
  echo "===== SFT $r ====="
  RUN=runs/$r python sft.py
done

# 4. Eval stories (cheap; always regenerated)
echo "===== eval generation ====="
python gen_eval.py
echo "PIPELINE DONE"
