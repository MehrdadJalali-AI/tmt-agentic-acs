#!/usr/bin/env bash
# Quick end-to-end check of the add-on on a small subset of the REAL main-run outputs (T3 only, seed 11).
# Needs the GPU server: trains the three T3 seed-11 single-modality runs if they do not exist yet (~1 h);
# these are the same runs the full add-on uses, so nothing is wasted. Writes only to */agents_smoke/ folders.
# Needs the local LLM for the last step; without it, the LLM step reports "not reachable" and stops.
set -euo pipefail
cd "$(dirname "$0")/.."
HORIZONS=T3 SEEDS=11 bash scripts/30_train_single_modality.sh "$@"
S=(--set "agents.source_seeds=[11]" --set agents.out_dir=agents_smoke --set agents.limit_stays=3000 --set ecg_tools.limit=2000
   --set "agents.horizons=[T3]" --set agents.e4_horizon=none --set eval.bootstrap_n=100 "$@")
python scripts/31_ecg_tools.py "${S[@]}"
python scripts/32_build_evidence.py "${S[@]}"
python scripts/33_train_agents.py "${S[@]}"
python scripts/34_fuse_evaluate.py "${S[@]}"
python scripts/40_reasoning.py --n 10 "${S[@]}" || echo "(LLM step skipped/failed — start scripts/39_start_llm.sh and rerun)"
echo "ADD-ON SMOKE TEST FINISHED"
