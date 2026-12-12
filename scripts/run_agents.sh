#!/usr/bin/env bash
# Agent + reasoning add-on: runs every step in order. Resumable (markers in logs/<run_tag>/done/agents_*).
#   bash scripts/run_agents.sh cpu    # CPU server: 05 TMT sensitivity -> 31 ECG tools -> 32 tool features + HEART
#   bash scripts/run_agents.sh gpu    # GPU server: 30 single-modality runs -> 33 agents -> 34 fusion (validation)
#   bash scripts/run_agents.sh llm    # GPU server, LLM running (39_start_llm.sh): 40 demo + validation sample
# One-time test evaluations are NOT automatic:  python scripts/34_fuse_evaluate.py --final
#                                               python scripts/40_reasoning.py --final
set -euo pipefail
STAGE="${1:-cpu}"; shift || true
EXTRA=("$@")
cd "$(dirname "$0")/.."
LOGS="$(python scripts/_cfg.py logs "${EXTRA[@]}")"; DONE="$LOGS/done"; mkdir -p "$DONE"
step() { local n="agents_$1"; shift
  if [[ -f "$DONE/$n" ]]; then echo "== skip $n (done)"; return; fi
  echo "== $(date '+%F %T') START $n"; "$@"; touch "$DONE/$n"; echo "== $(date '+%F %T') DONE  $n"; }
case "$STAGE" in
  cpu) step 05_tmt_sensitivity python scripts/05_tmt_sensitivity.py "${EXTRA[@]}"
       step 31_ecg_tools       python scripts/31_ecg_tools.py "${EXTRA[@]}"
       step 32_build_evidence  python scripts/32_build_evidence.py "${EXTRA[@]}" ;;
  gpu) [[ -f "$DONE/agents_32_build_evidence" ]] || { echo "run the cpu stage first"; exit 1; }
       step 30_single_modality bash scripts/30_train_single_modality.sh "${EXTRA[@]}"
       step 33_train_agents    python scripts/33_train_agents.py "${EXTRA[@]}"
       rm -f "$DONE/agents_34_fuse_evaluate"
       step 34_fuse_evaluate   python scripts/34_fuse_evaluate.py "${EXTRA[@]}" ;;
  llm) step 40_reasoning_demo  python scripts/40_reasoning.py --demo "${EXTRA[@]}"
       rm -f "$DONE/agents_40_reasoning_val"
       step 40_reasoning_val   python scripts/40_reasoning.py "${EXTRA[@]}" ;;
  *) echo "usage: run_agents.sh cpu|gpu|llm [--extra-config F] [--set k=v]"; exit 1 ;;
esac
