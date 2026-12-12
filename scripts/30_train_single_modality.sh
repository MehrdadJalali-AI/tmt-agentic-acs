#!/usr/bin/env bash
# Step 30 (GPU server): single-modality TMT runs that the agents need as modality-specific encoders.
# Existing runs (e.g. T3 ablations) are skipped; missing ones are trained (3 variants x 2 horizons x 3 seeds = 18 runs,
# roughly 10-30 min each on the H200). Finished runs are skipped; interrupted runs resume.
set -euo pipefail
cd "$(dirname "$0")/.."
HORIZONS="${HORIZONS:-T0 T1 T3}"; SEEDS="${SEEDS:-11 23 37}"
for H in $HORIZONS; do
  for V in ecg_only clin_only lab_only; do
    for S in $SEEDS; do
      echo "== $(date '+%F %T') $V $H seed $S"
      python scripts/10_train.py --variant "$V" --horizon "$H" --seed "$S" --resume "$@"
    done
  done
done
echo "single-modality runs complete"
