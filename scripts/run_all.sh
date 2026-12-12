#!/usr/bin/env bash
# Runs every step in order with one command. Resumable: finished steps are skipped
# (marker files in logs/<run_tag>/done/), training runs resume from their last checkpoint.
#
#   bash scripts/run_all.sh cpu     # CPU server: 00 check -> 01 cohort -> 02 ECG shards -> 03 features -> 04 splits -> 15 baselines
#   bash scripts/run_all.sh gpu     # GPU server: 10 training (all horizons x seeds + ablations) -> 20 evaluation (validation)
#   bash scripts/run_all.sh all     # both, if one machine has CPU cores and the GPU
# Extra arguments are passed to every Python step, e.g.
#   bash scripts/run_all.sh all --extra-config configs/smoke.yaml
# Re-run a finished step:  rm logs/<run_tag>/done/<step>
set -euo pipefail
STAGE="${1:-all}"; shift || true
EXTRA=("$@")
cd "$(dirname "$0")/.."
PY=python

cfg() { $PY scripts/_cfg.py "$1" "${EXTRA[@]}"; }

LOGS="$(cfg logs)"; DONE="$LOGS/done"; mkdir -p "$DONE"
step() {  # step <name> <command...>
  local name="$1"; shift
  if [[ -f "$DONE/$name" ]]; then echo "== skip $name (done)"; return; fi
  echo "== $(date '+%F %T') START $name"
  "$@"
  touch "$DONE/$name"
  echo "== $(date '+%F %T') DONE  $name"
}

if [[ "$STAGE" == "cpu" || "$STAGE" == "all" ]]; then
  step 00_check_data   $PY scripts/00_check_data.py "${EXTRA[@]}"
  step 01_build_cohort $PY scripts/01_build_cohort.py "${EXTRA[@]}"
  step 02_preprocess_ecg $PY scripts/02_preprocess_ecg.py "${EXTRA[@]}"
  step 03_build_clinical $PY scripts/03_build_clinical.py "${EXTRA[@]}"
  step 04_make_splits  $PY scripts/04_make_splits.py "${EXTRA[@]}"
  step 15_baselines    $PY scripts/15_baselines.py "${EXTRA[@]}"
fi

if [[ "$STAGE" == "gpu" || "$STAGE" == "all" ]]; then
  [[ -f "$DONE/04_make_splits" ]] || { echo "CPU steps not finished (missing $DONE/04_make_splits)"; exit 1; }
  while read -r VARIANT HORIZON SEED; do
    step "10_train_${VARIANT}_${HORIZON}_s${SEED}" \
      $PY scripts/10_train.py --variant "$VARIANT" --horizon "$HORIZON" --seed "$SEED" --resume "${EXTRA[@]}"
  done < <(cfg train_jobs)
  rm -f "$DONE/20_evaluate"            # always refresh the validation report
  step 20_evaluate $PY scripts/20_evaluate.py "${EXTRA[@]}"
  echo "Validation report: results/<run_tag>/val/ . The one-time test evaluation is NOT run automatically:"
  echo "  fill PREREGISTRATION.md, then: python scripts/20_evaluate.py --final"
fi
