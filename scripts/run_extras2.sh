#!/usr/bin/env bash
# Extras package 2 (12 Dec 2026). Independent of run_agents.sh and run_extras.sh: own scripts, own outputs,
# own done-markers (logs/<run_tag>/done/extras2_*). Nothing that is already running is touched.
#
#   bash scripts/run_extras2.sh robustness       # GPU, ~1-2 h: missing modality / temporal truncation / ECG noise (T3)
#   bash scripts/run_extras2.sh robustness-early # GPU, ~20 min: missing-modality tests at T0 and T1
#   bash scripts/run_extras2.sh metrics          # CPU, minutes: F1, accuracy, sens/spec/PPV/NPV at 4 thresholds
#   bash scripts/run_extras2.sh timing           # any, seconds: training time per run (+ inference speed from robustness)
#   bash scripts/run_extras2.sh notrop           # CPU prep -> GPU: 3 TMT seeds at T3 WITHOUT troponin (~1-2 h)
#                                                #   -> CPU: baselines without troponin -> comparison table
#   bash scripts/run_extras2.sh all              # everything above in this order (GPU server)
set -euo pipefail
STAGE="${1:-}"; shift || true
EXTRA=("$@")
cd "$(dirname "$0")/.."
read -r _P _R _C LOGS <<< "$(python scripts/_cfg.py tag_dirs "${EXTRA[@]}")"
DONE="$LOGS/done"; mkdir -p "$DONE"
step() { local n="extras2_$1"; shift
  if [[ -f "$DONE/$n" ]]; then echo "== skip $n (done)"; return; fi
  echo "== $(date '+%F %T') START $n"; "$@"; touch "$DONE/$n"; echo "== $(date '+%F %T') DONE  $n"; }
NT=(--set project.run_tag=notrop "${EXTRA[@]}")
notrop() {
  step 53_prepare_notrop python scripts/53_prepare_notrop.py "${EXTRA[@]}"
  for S in 11 23 37; do
    step "notrop_train_s$S" python scripts/10_train.py --variant main --horizon T3 --seed "$S" --resume "${NT[@]}"
  done
  step notrop_baselines python scripts/15_baselines.py "${NT[@]}" --set "train.horizons=[T3]"
  rm -f "$DONE/extras2_54_compare_notrop"
  step 54_compare_notrop python scripts/54_compare_notrop.py "${EXTRA[@]}"
}
case "$STAGE" in
  robustness)       step 50_robustness_T3 python scripts/50_robustness.py "${EXTRA[@]}" ;;
  robustness-early) step 50_robustness_T0T1 python scripts/50_robustness.py --horizons T0 T1 --families modality "${EXTRA[@]}" ;;
  metrics)          rm -f "$DONE/extras2_51_operating_points"; step 51_operating_points python scripts/51_operating_points.py "${EXTRA[@]}" ;;
  timing)           python scripts/52_timing.py "${EXTRA[@]}" ;;
  notrop)           notrop ;;
  all)
    step 50_robustness_T3 python scripts/50_robustness.py "${EXTRA[@]}"
    step 50_robustness_T0T1 python scripts/50_robustness.py --horizons T0 T1 --families modality "${EXTRA[@]}"
    rm -f "$DONE/extras2_51_operating_points"; step 51_operating_points python scripts/51_operating_points.py "${EXTRA[@]}"
    notrop
    python scripts/52_timing.py "${EXTRA[@]}" ;;
  *) echo "usage: run_extras2.sh robustness|robustness-early|metrics|timing|notrop|all [--extra-config F] [--set k=v]"; exit 1 ;;
esac
