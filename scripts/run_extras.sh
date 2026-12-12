#!/usr/bin/env bash
# Extras package 1 (12 Dec 2026). Independent of run_agents.sh: own steps, own outputs, own done-markers
# (logs/<run_tag>/done/extras_*). Safe to run while run_agents.sh is running.
#
#   bash scripts/run_extras.sh tables     # CPU, minutes: Table 1, Table 2, audit counts  (any time)
#   bash scripts/run_extras.sh enriched   # GPU (or CPU, slower): proposal-aligned agents on the ENRICHED z_m of the
#                                         # full TMT + fusion on validation. Needs: run_agents.sh cpu finished
#                                         # (tool features); does NOT need the single-modality runs of step 30.
#   bash scripts/run_extras.sh export     # any time: zip of aggregate results -> results/<run_tag>/export/
#
# One-time test evaluation of the enriched variant (only after freezing, separate lock):
#   python scripts/34_fuse_evaluate.py --final --extra-config configs/agents_enriched.yaml
set -euo pipefail
STAGE="${1:-}"; shift || true
EXTRA=("$@")
cd "$(dirname "$0")/.."
read -r PROC RES _CK LOGS <<< "$(python scripts/_cfg.py tag_dirs "${EXTRA[@]}")"
DONE="$LOGS/done"; mkdir -p "$DONE"
step() { local n="extras_$1"; shift
  if [[ -f "$DONE/$n" ]]; then echo "== skip $n (done)"; return; fi
  echo "== $(date '+%F %T') START $n"; "$@"; touch "$DONE/$n"; echo "== $(date '+%F %T') DONE  $n"; }
EN=(--extra-config configs/agents_enriched.yaml "${EXTRA[@]}")
case "$STAGE" in
  tables) step 06_cohort_tables python scripts/06_cohort_tables.py "${EXTRA[@]}" ;;
  enriched)
    [[ -f "$DONE/agents_32_build_evidence" ]] || { echo "first finish: bash scripts/run_agents.sh cpu"; exit 1; }
    # reuse the tool features and modified-HEART predictions of the main agent run (identical inputs)
    mkdir -p "$PROC/agents_enriched" "$RES/agents_enriched"
    for f in "$PROC"/agents/ecg_tools.parquet "$PROC"/agents/ecg_prior_link.parquet "$PROC"/agents/ecg_tools_summary.json "$PROC"/agents/tools_T*.parquet; do
      [[ -e "$PROC/agents_enriched/$(basename "$f")" ]] || ln -s "$f" "$PROC/agents_enriched/$(basename "$f")"
    done
    [[ -e "$RES/agents_enriched/heart" ]] || ln -s "$RES/agents/heart" "$RES/agents_enriched/heart"
    step 33_enriched python scripts/33_train_agents.py "${EN[@]}"
    rm -f "$DONE/extras_34_enriched"
    step 34_enriched python scripts/34_fuse_evaluate.py "${EN[@]}" ;;
  export) python scripts/41_export_aggregates.py "${EXTRA[@]}" ;;
  *) echo "usage: run_extras.sh tables|enriched|export [--extra-config F] [--set k=v]"; exit 1 ;;
esac
