#!/usr/bin/env python
"""Step 52 (any server): training time and size of every run, from runs/*/history.csv (+ inference speed from
results/<run_tag>/robustness/timing.json if step 50 has run). Seconds; no patient data.

  python scripts/52_timing.py
Output: results/<run_tag>/timing/training_time_runs.csv, training_time_summary.csv
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from acsrisk.common import Paths, base_parser, config_from_args, setup_logging  # noqa: E402


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("52_timing", cfg, paths)
    out = paths.results / "timing"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted((paths.results / "runs").glob("*")):
        hf, mf = d / "history.csv", d / "meta.json"
        if not hf.exists():
            continue
        h = pd.read_csv(hf)
        meta = json.loads(mf.read_text()) if mf.exists() else {}
        variant, horizon, seed = d.name.rsplit("_", 2)
        rows.append({"run": d.name, "variant": variant, "horizon": horizon, "seed": seed[1:],
                     "epochs": len(h), "best_epoch": meta.get("best_epoch"),
                     "seconds_per_epoch_median": float(h["seconds"].median()) if "seconds" in h else None,
                     "total_minutes": float(h["seconds"].sum() / 60) if "seconds" in h else None,
                     "device": meta.get("device")})
    df = pd.DataFrame(rows)
    df.to_csv(out / "training_time_runs.csv", index=False)
    summ = (df.groupby(["variant", "horizon"])
            .agg(runs=("run", "size"), epochs_median=("epochs", "median"),
                 sec_per_epoch_median=("seconds_per_epoch_median", "median"),
                 minutes_per_run_median=("total_minutes", "median"), minutes_total=("total_minutes", "sum"))
            .reset_index())
    summ.to_csv(out / "training_time_summary.csv", index=False)
    tj = paths.results / "robustness" / "timing.json"
    if tj.exists():
        (out / "inference_timing.json").write_text(tj.read_text())
    log.info("training time summary:\n%s", summ.to_string(index=False))
    log.info("total GPU training time: %.1f h over %d runs", df.total_minutes.sum() / 60, len(df))


if __name__ == "__main__":
    main()
