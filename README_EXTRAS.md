# Extras package 1 (12 Dec 2026) — runs NEXT TO the agent add-on, changes nothing that is running

The scripts and configuration are included in this repository. Set up the environment and
restricted data separately as described in the main README.
Own done-markers: `logs/main/done/extras_*`. Own outputs: `results/main/tables/`, `results/main/agents_enriched/`,
`results/main/export/`.

Run each in its own tmux window (`tmux new -s extras`):

| # | When | Command | Server | Time |
|---|---|---|---|---|
| 1 | now, in parallel | `bash scripts/run_extras.sh tables` | CPU or GPU | minutes |
| 2 | after `run_agents.sh cpu` has finished | `bash scripts/run_extras.sh enriched` | GPU (CPU works, slower) | ~0.5–1 h |
| 3 | whenever you want to send me results | `bash scripts/run_extras.sh export` | any | 1 min |

1. **tables** — Table 1 (characteristics by outcome and by split), Table 2 (data available at T0/T1/T3),
   `audit_counts.csv` (numbers for the limitations paragraph) → `results/main/tables/`.
2. **enriched** — the proposal-aligned agent variant (proposal Phase 3–4): each agent reads the
   cross-attention-enriched representation z_m of the full TMT (`runs/main_<T>_s{11,23,37}`, already trained).
   It reuses the tool features and HEART predictions of the main agent run (symlinks, no recomputation) and
   writes everything to `agents_enriched/`. Together with the single-modality agents of `run_agents.sh gpu`
   this gives the comparison "enriched vs modality-specific representations" for the paper.
   It can run on the GPU while `run_agents.sh gpu` is training (the agent heads are small).
   One-time test evaluation later, separate lock:
   `python scripts/34_fuse_evaluate.py --final --extra-config configs/agents_enriched.yaml`
3. **export** — creates a candidate archive under `results/main/export/`. The script excludes certain
   file extensions and names and checks for several common identifier fields, but it does not prove that
   every file is safe to share. Review every candidate, including figures and free text, before export.
   Patient-level files, clinician rating sheets and their keys must remain on the authorized server.
