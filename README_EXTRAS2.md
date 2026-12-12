# Extras package 2 (12 Dec 2026) — robustness, F1/accuracy, timing, model without troponin

The scripts are included in this repository; set up the environment and data separately.
Files include `scripts/run_extras2.sh`, `scripts/50_robustness.py`, `scripts/51_operating_points.py`,
`scripts/52_timing.py`, `scripts/53_prepare_notrop.py`, `scripts/54_compare_notrop.py`, this README.
Own done-markers `logs/main/done/extras2_*`; nothing of `run_agents.sh` / `run_extras.sh` is touched.
Needs finished TMT runs and baselines, not the agent add-on. The `all` command includes
analyses of test splits; plan and document test access before running it.

Run on the GPU server in its own tmux window (`tmux new -s extras2`). Either everything at once:
```bash
bash scripts/run_extras2.sh all          # ~3-4 h in total
```
or step by step:

| Command | Server | Time | What |
|---|---|---|---|
| `bash scripts/run_extras2.sh robustness` | GPU | 1–2 h | T3: remove each modality / pair at test time (full TMT vs. TMT without modality dropout); temporal truncation (no prior ECGs, no historical labs, last 8/16/32 events, no troponin tokens); ECG noise (baseline wander, EMG, 60 Hz) at SNR 24/18/12/6 dB; inference speed |
| `bash scripts/run_extras2.sh robustness-early` | GPU | ~20 min | missing-modality tests at T0 and T1 |
| `bash scripts/run_extras2.sh metrics` | CPU or GPU | minutes | F1-score, accuracy, balanced accuracy, sens/spec/PPV/NPV at 4 thresholds chosen on validation (rule-out, rule-in, Youden, F1-optimal) for TMT and baselines |
| `bash scripts/run_extras2.sh timing` | any | seconds | training time per run from the run histories (+ inference speed) |
| `bash scripts/run_extras2.sh notrop` | GPU | 1–2 h | label-circularity check: builds `data/processed/notrop/` (troponin removed, everything else symlinked), retrains the TMT at T3 with seeds 11/23/37 and the tabular baselines without troponin, then compares with/without troponin |

Notes
- Running in parallel with `run_agents.sh gpu` is possible (H200 memory is sufficient) but both get slower;
  if you prefer, start `notrop` after the single-modality runs of the agent add-on are finished.
- All steps are resumable; finished steps are skipped. `metrics` and the comparison are always recomputed.
- Outputs (aggregate only): `results/main/robustness/`, `results/main/operating_points/`, `results/main/timing/`,
  `results/main/notrop_sensitivity/`. The notrop model itself lives under `results/notrop/` and
  `checkpoints/notrop/`.
- These analyses use the frozen models; robustness and F1/accuracy were planned in the proposal, the
  no-troponin model is a post-hoc sensitivity analysis. None of them changes the model or its thresholds.
- To send me the results: `bash scripts/run_extras.sh export` (from extras package 1) — it already includes
  these new folders.
