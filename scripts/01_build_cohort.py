#!/usr/bin/env python
"""Step 01 (CPU server): ACS cohort, prediction times T0/T1/T3, labels and ECG links.

Implements docs/01_COHORT_AND_LABELS.md §2–4:
  adult ED stays -> index ECG within [-30, +120] min of arrival -> suspected ACS
  (chest-pain complaint OR troponin within 3 h) -> de-duplicate stays < 6 h apart
  -> labels (encounter ACS, type-2 MI, STEMI, principal-diagnosis ACS, 30-day MACE).
Also performs the single streaming pass over labevents and caches it for step 03.
Outputs (data/processed/<run_tag>/): cohort.parquet, ecg_links.parquet, labs_long.parquet,
cohort_flow.csv  (+ results/<run_tag>/tables/cohort_flow.csv)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from acsrisk import cohort as C  # noqa: E402
from acsrisk.common import Paths, Timer, base_parser, config_from_args, setup_logging, write_json  # noqa: E402
from acsrisk.mimic import read_record_list, stream_labevents  # noqa: E402


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("01_build_cohort", cfg, paths)
    flow = []

    with Timer(log, "adult ED stays"):
        stays = C.adult_ed_stays(paths, cfg)
    flow.append(C.flow_row("1_adult_ed_stays_with_disposition", stays))
    with Timer(log, "index ECG"):
        records = read_record_list(paths)
        stays = C.attach_index_ecg(stays, records, cfg)
    flow.append(C.flow_row("2_index_ecg_in_window", stays))

    with Timer(log, "labevents streaming pass (configured items, candidate subjects)"):
        itemids = sorted({i for ids in cfg["labs"]["items"].values() for i in ids})
        labs = stream_labevents(paths, itemids, stays["subject_id"].unique(), log)

    with Timer(log, "suspected ACS + dedup"):
        stays = C.suspected_acs(stays, paths, labs, cfg)
        flow.append(C.flow_row(f"3_suspected_acs_{cfg['cohort']['definition']}", stays))
        stays = C.dedup(stays, cfg)
        flow.append(C.flow_row("4_dedup_within_hours", stays))

    if cfg["cohort"]["max_subjects"]:
        stays = C.subsample_subjects(stays, cfg["cohort"]["max_subjects"], cfg["splits"]["seed"])
        flow.append(C.flow_row(f"4b_subsample_{cfg['cohort']['max_subjects']}_subjects", stays))
        log.warning("SUBSAMPLED cohort (max_subjects=%s) — smoke/debug run only", cfg["cohort"]["max_subjects"])

    with Timer(log, "horizons + labels"):
        c = C.add_horizons(stays.reset_index(drop=True), cfg)
        c = C.encounter_labels(c, paths, cfg)
        c["label_mace30"] = C.mace30(c, paths, cfg)
    C.log_prevalence(log, c)

    with Timer(log, "ECG links"):
        links = C.ecg_links(c, records, cfg)
    log.info("ECG links: %d (index=%d current=%d prior=%d), unique ECGs=%d", len(links),
             (links.role == "index").sum(), (links.role == "current").sum(), (links.role == "prior").sum(),
             links.study_id.nunique())

    labs = labs[labs["subject_id"].isin(c["subject_id"])]
    cols = ["stay_id", "subject_id", "hadm_id", "t_arr", "outtime", "t_ecg_index", "index_study_id",
            *cfg["cohort"]["horizons"], "age", "sex", "race", "arrival_transport", "anchor_year_group", "dod",
            "cc_chest_pain", "cc_broad", "early_troponin", "label_acs", "label_mace30", "label_type2mi",
            "label_stemi", "label_acs_principal"]
    c[cols].to_parquet(paths.processed / "cohort.parquet", index=False)
    links.to_parquet(paths.processed / "ecg_links.parquet", index=False)
    labs.to_parquet(paths.processed / "labs_long.parquet", index=False)
    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(paths.processed / "cohort_flow.csv", index=False)
    (paths.results / "tables").mkdir(parents=True, exist_ok=True)
    flow_df.to_csv(paths.results / "tables" / "cohort_flow.csv", index=False)
    for _, r in flow_df.iterrows():
        log.info("FLOW %-40s stays=%8d patients=%8d", r["step"], r["stays"], r["patients"])
    write_json(paths.processed / "cohort_summary.json",
               {"stays": len(c), "patients": int(c.subject_id.nunique()),
                "label_acs": int(c.label_acs.sum()), "label_mace30": int(c.label_mace30.sum()),
                "ecgs_to_preprocess": int(links.study_id.nunique())})


if __name__ == "__main__":
    main()
