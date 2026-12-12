#!/usr/bin/env python
"""Step 04 (CPU server): ECG-QC exclusion, patient-level splits and leakage checks.

1. drop stays whose index ECG failed QC (final CONSORT step)
2. temporal hold-out = patients in splits.temporal_holdout_group (anchor_year_group)
3. remaining patients -> stratified train/val/select/calib/test (fractions in config)
4. leakage checks: no patient in two splits; every input time-stamp <= prediction time
Outputs: cohort_final.parquet, splits.parquet (+ SHA256), split summary table
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from acsrisk.common import Paths, base_parser, config_from_args, setup_logging, sha256_file, write_json  # noqa: E402
from acsrisk.cohort import flow_row  # noqa: E402
from acsrisk.splits import ALL_SPLITS, check_no_leakage, make_splits  # noqa: E402


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("04_make_splits", cfg, paths)
    c = pd.read_parquet(paths.processed / "cohort.parquet")
    eidx = pd.read_parquet(paths.processed / "ecg_index.parquet")
    flow = pd.read_csv(paths.processed / "cohort_flow.csv")

    ok = set(eidx.loc[eidx["qc"] == "ok", "study_id"])
    c = c[c["index_study_id"].isin(ok)].copy()
    flow = flow[flow["step"] != "5_index_ecg_passes_qc"]          # idempotent re-runs
    flow = pd.concat([flow, pd.DataFrame([flow_row("5_index_ecg_passes_qc", c)])], ignore_index=True)
    splits = make_splits(c, cfg)
    check_no_leakage(splits)
    c = c.merge(splits, on="subject_id")

    for h in cfg["cohort"]["horizons"]:
        ev = pd.read_parquet(paths.processed / f"events_{h}.parquet", columns=["stay_id", "dt_hours"])
        if (ev["dt_hours"] < -1e-9).any():
            raise AssertionError(f"LEAKAGE in events_{h}")
    links = pd.read_parquet(paths.processed / "ecg_links.parquet")
    if not links[links.role == "index"].merge(c[["stay_id", "T0"]], on="stay_id").eval("ecg_time <= T0").all():
        raise AssertionError("index ECG later than T0")

    c.to_parquet(paths.processed / "cohort_final.parquet", index=False)
    splits.to_parquet(paths.processed / "splits.parquet", index=False)
    digest = sha256_file(paths.processed / "splits.parquet")
    flow.to_csv(paths.processed / "cohort_flow.csv", index=False)
    flow.to_csv(paths.results / "tables" / "cohort_flow.csv", index=False)

    summ = (c.groupby("split").agg(stays=("stay_id", "size"), patients=("subject_id", "nunique"),
                                   acs=("label_acs", "sum"), mace30=("label_mace30", "sum"))
            .reindex(ALL_SPLITS).fillna(0).astype(int))
    summ["acs_prevalence_%"] = (100 * summ["acs"] / summ["stays"].clip(lower=1)).round(2)
    summ.to_csv(paths.results / "tables" / "splits_summary.csv")
    for s, r in summ.iterrows():
        log.info("SPLIT %-14s stays=%7d patients=%7d acs=%6d (%.2f%%)", s, r.stays, r.patients, r.acs,
                 r["acs_prevalence_%"])
    write_json(paths.processed / "splits_meta.json",
               {"sha256": digest, "holdout_group": cfg["splits"]["temporal_holdout_group"],
                "fractions": cfg["splits"]["fractions"], "seed": cfg["splits"]["seed"]})
    log.info("leakage checks passed; splits sha256=%s", digest)


if __name__ == "__main__":
    main()
