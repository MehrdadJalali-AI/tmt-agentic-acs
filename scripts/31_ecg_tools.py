#!/usr/bin/env python
"""Step 31 (CPU server, 32 cores): deterministic ECG measurements for the ECG agent.

For every cohort stay: the index ECG and the most recent prior ECG (if any). Reads the RAW WFDB files
(mV is needed; the training shards are z-scored), builds a median beat per lead, measures ST deviation
at J+60 ms, applies 4th-UDMI ST-elevation/-depression thresholds in adjacent leads, and adds machine-
statement flags (LBBB/paced; ST-elevation wording) from machine_measurements.csv.
Also reports agreement between the tool's ST-elevation flag and the machine statement (tool sanity check).
Output: data/processed/<run_tag>/ecg_tools.parquet
"""

import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk.agents import agent_config, agent_parser, agent_proc  # noqa: E402
from acsrisk.agents.tools import LEADS, ecg_measure, statement_flags, st_flags  # noqa: E402
from acsrisk.common import Paths, Timer, setup_logging, write_json  # noqa: E402
from acsrisk.mimic import read_record_list  # noqa: E402


def main():
    args = agent_parser(__doc__).parse_args()
    cfg = agent_config(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("31_ecg_tools", cfg, paths)
    t = cfg["ecg_tools"]
    c = pd.read_parquet(paths.processed / "cohort_final.parquet")
    links = pd.read_parquet(paths.processed / "ecg_links.parquet")
    prior = (links[links["role"] == "prior"].sort_values("ecg_time").groupby("stay_id").tail(1)
             [["stay_id", "study_id"]].rename(columns={"study_id": "prior_study_id"}))
    targets = pd.concat([c["index_study_id"], prior["prior_study_id"]]).dropna().astype("int64").unique()
    if t["limit"]:
        targets = targets[: t["limit"]]
    rec = read_record_list(paths).drop_duplicates("study_id").set_index("study_id")
    eidx = pd.read_parquet(paths.processed / "ecg_index.parquet").set_index("study_id")
    qrs = eidx["mm_qrs"].reindex(targets).to_numpy()
    jobs = [(int(s), paths.raw_ecg / rec.at[s, "path"], t, float(q)) for s, q in zip(targets, qrs)]
    log.info("measuring %d ECGs (index + latest prior)", len(jobs))
    with Timer(log, "ECG tool"), Pool(cfg["compute"]["n_workers"]) as pool:
        res = pool.map(ecg_measure, jobs, chunksize=64)
    st = pd.DataFrame(res)
    for lead in LEADS:
        if f"st_{lead}" not in st:
            st[f"st_{lead}"] = np.nan
    log.info("tool succeeded for %d / %d ECGs (%.1f%%)", int(st.tool_ok.sum()), len(st), 100 * st.tool_ok.mean())

    # demographics of the stay the ECG belongs to (thresholds depend on sex/age)
    who = pd.concat([c[["index_study_id", "sex", "age"]].rename(columns={"index_study_id": "study_id"}),
                     prior.merge(c[["stay_id", "sex", "age"]], on="stay_id")[["prior_study_id", "sex", "age"]]
                     .rename(columns={"prior_study_id": "study_id"})]).drop_duplicates("study_id")
    st = st.merge(who, on="study_id", how="left")
    flags = st_flags(st, (st["sex"] == "M").astype(int), st["age"], t)
    mm = pd.read_csv(paths.raw_ecg / "machine_measurements.csv",
                     usecols=lambda col: col == "study_id" or col.startswith("report_"), low_memory=False)
    mm = mm[mm["study_id"].isin(targets)].drop_duplicates("study_id")
    stmt = statement_flags(mm, t)
    out = st.drop(columns=["sex", "age"]).merge(flags, on="study_id", how="left").merge(stmt, on="study_id", how="left")
    out.to_parquet(agent_proc(cfg, paths) / "ecg_tools.parquet", index=False)
    prior.to_parquet(agent_proc(cfg, paths) / "ecg_prior_link.parquet", index=False)

    ok = out[out["tool_ok"] == 1]
    agree = pd.crosstab(ok["ste_flag"], ok["stmt_st_elevation_text"])
    summ = {"n": len(out), "tool_ok": int(out.tool_ok.sum()), "ste_flag_rate": float(ok.ste_flag.mean()),
            "std_flag_rate": float(ok.std_flag.mean()), "lbbb_paced_rate": float(out.stmt_lbbb_or_paced.mean()),
            "agreement_ste_vs_statement": agree.to_dict()}
    if ok["stmt_st_elevation_text"].sum() > 0:
        tp = ((ok.ste_flag == 1) & (ok.stmt_st_elevation_text == 1)).sum()
        summ["sensitivity_vs_statement"] = float(tp / ok.stmt_st_elevation_text.sum())
        summ["specificity_vs_statement"] = float(((ok.ste_flag == 0) & (ok.stmt_st_elevation_text == 0)).sum()
                                                 / max((ok.stmt_st_elevation_text == 0).sum(), 1))
    write_json(agent_proc(cfg, paths) / "ecg_tools_summary.json", summ)
    log.info("ECG tool summary: %s", {k: v for k, v in summ.items() if k != "agreement_ste_vs_statement"})


if __name__ == "__main__":
    main()
