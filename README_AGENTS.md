# Agent + reasoning add-on (Stage 2 of the ACS project)

Adds the three modality agents, evidence fusion with deferral, the modified-HEART comparator, the
evidence-aware reasoning layer with a LOCAL LLM, and post-hoc TMT sensitivity analyses to the existing
server package. It only reads what the TMT run already produced (`data/processed/main/`, `runs/`,
`results/main/`) and writes into new folders:

| What | Where (under `~/vault/Sabzevari`) |
|---|---|
| tool features, evidence (patient-level) | `data/processed/main/agents/` |
| agent outputs, fusion, HEART, tables, figures | `results/main/agents/` |
| reasoning outputs (patient-level: explanations, rating sheet) | `results/main/agents/reasoning/` |
| new single-modality TMT runs (T0, T1) | `runs/{ecg,clin,lab}_only_{T0,T1,T3}_s{11,23,37}/` |

Nothing in the existing results is changed or overwritten.

## 1. Install (once)

Unzip so the files land **inside the existing package folder** (it adds files, replaces none of the
TMT code except `30_train_single_modality.sh`, which is new):

```bash
cd ~/vault/Sabzevari/server_package
unzip -o ~/vault/Sabzevari/agents_addon.zip -d .
conda activate ~/vault/Sabzevari/env      # same env as before, no new packages
```

## 2. Run order

Always inside tmux (`tmux new -s agents`, detach with Ctrl-B D, back with `tmux attach -t agents`).

| Step | Server | Command | Time (estimate) |
|---|---|---|---|
| A | CPU (32 cores) | `bash scripts/run_agents.sh cpu` | 1–3 h (ECG measurement of ~120k ECGs dominates) |
| B | GPU (H200) | `bash scripts/run_agents.sh gpu` | 18 single-modality runs (≈10–30 min each; existing ones are skipped) + agents ≈ 1 h |
| C | GPU, second tmux window | `bash scripts/39_start_llm.sh` (leave running) | first time: env + ~15 GB model download |
| D | GPU, first window | `bash scripts/run_agents.sh llm` | ≈ 1–2 h for 500 validation cases |
| E | — | **stop the GPU server** (Hub Control Panel → Stop My Server) | |

Optional quick check before B/D (GPU server; ≈1 h, writes only to `*/agents_smoke/`):
`bash scripts/agents_smoke.sh`

Every step is resumable: finished steps are marked in `logs/main/done/agents_*` and skipped.
Step A can run while the GPU is busy with something else; B needs A.

### What each step produces (all on validation; test is not touched)

- `05` → `results/main/agents/tmt_sensitivity/`: TMT vs baselines on post-hoc subsets
  (chest-pain-only, index ECG by T1, still in ED at T3, strict = all) — answers audit issues 1–3.
- `31/32` → automated ST measurements (4th UDMI thresholds), agreement with the machine statements,
  lab and clinical tool features, modified HEART (no History) predictions.
- `30/33` → agent outputs per horizon; `e4_heads_val.csv` (head × input comparison at T3: deep ensemble,
  MLP, MC-dropout, logistic, GBM × [embedding+tools, embedding only, tools only]); `e5_uncertainty_val.csv`.
- `34` → fusion variants vs full TMT vs modified HEART, deferral at 90 % coverage, risk–coverage figure;
  `fused_<T>.parquet` feeds the reasoning layer.
- `40` → `faithfulness.csv/.tex` (schema validity, verifier pass, claim grounding precision,
  hallucinated findings, risk-category consistency for ours vs unconstrained LLM vs template),
  `zero_shot_vs_pipeline.csv`, synthetic demo case for the manuscript figure,
  clinician rating sheet + separate key (server only).

## 3. One-time test evaluation (only after the validation results are reviewed and frozen)

```bash
python scripts/34_fuse_evaluate.py --final     # agents/fusion on test + test_temporal, writes LOCK
python scripts/40_reasoning.py --final          # reasoning on a test sample (LLM must be running), own LOCK
```
Both refuse to run a second time unless the explicit `--force` override is used. Do not bypass
the lock to select favorable results. Write the frozen choices (default fusion variant, head, deferral
coverage, LLM model) into PREREGISTRATION.md **before** running them.

## 4. What may leave the server

Only aggregate tables, figures and metrics that have passed a separate privacy and disclosure review.
**Never**: anything in `data/processed/`, `*_patient_level.*`, `fused_*.parquet`, `agent_outputs_*`,
the rating sheet and its key. (The demo case is synthetic and may leave.) The LLM runs on 127.0.0.1 only; the client
refuses any non-local endpoint (DUA: no external LLM with credentialed data).

## 5. TODO / open points (please decide)

1. **Knowledge base** `src/acsrisk/reasoning/kb/guideline_statements.jsonl` — 12 paraphrased statements
   (4th UDMI, ESC 2023 ACS, AHA/ACC 2021 chest pain) marked DRAFT; a clinician must check wording and
   section numbers (marked VERIFY) before the final run.
2. **ECG tool** — ST measurement from the median beat is an approximation (J point = R peak + half the
   machine-measured QRS duration, ST read at J+60 ms). Its agreement with the machine statement is reported in
   `ecg_tools_summary.json`; report it as a limitation.
3. **Agent heads are fitted on the train split**, whose embeddings the TMT encoders were trained on
   (possible optimism of the agent heads). Early stopping uses `select`, calibration `calib`, so
   validation estimates are clean. Alternative: `--set agents.fit_split=select` (less data, no overlap).
4. **Test set already opened for the TMT** — the TMT sensitivity analyses (05) are post-hoc and must be
   labelled as such; the agent layer gets its own, separate one-time test evaluation.
5. **LLM model**: Qwen2.5-7B-Instruct (open weights, local). Larger models (e.g. 32B/72B) fit on the H200;
   change with `bash scripts/39_start_llm.sh <model>` and `--set reasoning.model=<model>`.
6. **Amirabbas** must have his own PhysioNet credentialing before he gets access to any of these outputs.
7. Clinician rating of explanations (blinded sheet) is optional for this manuscript; without it, report
   only the automated faithfulness metrics.
