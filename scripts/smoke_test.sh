#!/usr/bin/env bash
# Whole pipeline on ~500 real patients in < 30 min (needs MIMIC-IV, MIMIC-IV-ED and MIMIC-IV-ECG).
# Starts fresh every time; outputs go to */smoke/ and never mix with the main run.
# Extra arguments are forwarded, e.g. --set paths.root=/other/path
# Run it on the GPU server (it also works on the CPU server; training then runs on CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
read -r PROC RES CK LOGS < <(python scripts/_cfg.py tag_dirs --extra-config configs/smoke.yaml "$@")
for d in "$PROC" "$RES" "$CK" "$LOGS/done"; do
  [[ "$d" == *"/smoke"* ]] && rm -rf "$d"           # safety: only ever delete */smoke* folders
done
bash scripts/run_all.sh all --extra-config configs/smoke.yaml "$@"
echo "SMOKE TEST PASSED in $(( ($(date +%s) - START) / 60 )) min — see $RES/val/ and $LOGS/"
