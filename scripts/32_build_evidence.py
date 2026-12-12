#!/usr/bin/env python
"""Step 32 (CPU): agent tool features per horizon (availability-time rules) + modified HEART baseline.

For horizon T: ECG tool values count only if the index ECG was recorded <= T (prior ECGs always precede
arrival); lab tools use results with storetime <= T; clinical tools use triage + vitals <= T.
Outputs (data/processed/<run_tag>/): tools_<T>.parquet (columns prefixed ecg__ / clin__ / lab__)
           results/<run_tag>/agents/heart/heart_mod_<T>/predictions.parquet (+ score distribution)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk.agents import agent_config, agent_dir, agent_parser, agent_proc  # noqa: E402
from acsrisk.agents.tools import LEADS, clinical_tool, lab_tool, modified_heart  # noqa: E402
from acsrisk.common import Paths, setup_logging, write_json  # noqa: E402

ECG_COLS = ["ste_flag", "std_flag", "st_max_elev_mv", "st_max_depr_mv", "stmt_lbbb_or_paced",
            "stmt_st_elevation_text", "tool_ok"]


def main():
    args = agent_parser(__doc__).parse_args()
    cfg = agent_config(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("32_build_evidence", cfg, paths)
    c = pd.read_parquet(paths.processed / "cohort_final.parquet")
    tools = pd.read_parquet(agent_proc(cfg, paths) / "ecg_tools.parquet").set_index("study_id")
    prior = pd.read_parquet(agent_proc(cfg, paths) / "ecg_prior_link.parquet")
    eidx = pd.read_parquet(paths.processed / "ecg_index.parquet").set_index("study_id")
    st_cols = [f"st_{lead}" for lead in LEADS]
    idx_feat = tools.reindex(c["index_study_id"])[ECG_COLS + st_cols].reset_index(drop=True)
    mm = eidx.reindex(c["index_study_id"])[["mm_hr", "mm_qrs", "mm_qtc"]].reset_index(drop=True)
    pr = c[["stay_id"]].merge(prior, on="stay_id", how="left")
    pr_feat = tools.reindex(pr["prior_study_id"])[st_cols].reset_index(drop=True)
    delta = idx_feat[st_cols].to_numpy() - pr_feat.to_numpy()
    out_dir = agent_dir(cfg, paths) / "heart"

    for h in cfg["agents"]["horizons"]:
        static = pd.read_parquet(paths.processed / f"static_{h}.parquet")
        events = pd.read_parquet(paths.processed / f"events_{h}.parquet")
        labsum = pd.read_parquet(paths.processed / f"labsum_{h}.parquet")
        avail = (c["t_ecg_index"] <= c[h]).to_numpy()
        ecg = pd.DataFrame({"stay_id": c["stay_id"]})
        for col in ECG_COLS:
            ecg[col] = np.where(avail, idx_feat[col].to_numpy(dtype=float), np.nan)
        for col in ("mm_hr", "mm_qrs", "mm_qtc"):
            ecg[col] = np.where(avail, mm[col].to_numpy(dtype=float), np.nan)
        with np.errstate(all="ignore"):
            ecg["delta_st_max_elev_mv"] = np.where(avail, np.nanmax(delta, axis=1), np.nan)
            ecg["delta_st_max_depr_mv"] = np.where(avail, np.nanmin(delta, axis=1), np.nan)
        ecg["has_prior_ecg"] = pr["prior_study_id"].notna().astype(float).to_numpy()
        clin = clinical_tool(static, events)
        lab = lab_tool(c, labsum, events)
        heart = modified_heart(ecg, clin, lab)
        T = (c[["stay_id"]]
             .merge(ecg.add_prefix("ecg__").rename(columns={"ecg__stay_id": "stay_id"}), on="stay_id")
             .merge(clin.add_prefix("clin__").rename(columns={"clin__stay_id": "stay_id"}), on="stay_id")
             .merge(lab.add_prefix("lab__").rename(columns={"lab__stay_id": "stay_id"}), on="stay_id")
             .merge(heart, on="stay_id"))
        T.to_parquet(agent_proc(cfg, paths) / f"tools_{h}.parquet", index=False)
        d = out_dir / f"heart_mod_{h}"
        d.mkdir(parents=True, exist_ok=True)
        hp = c[["stay_id", "subject_id", "split", "label_acs"]].rename(columns={"label_acs": "y"}).merge(
            heart[["stay_id", "heart_mod"]], on="stay_id")
        hp["p_joint"] = hp["heart_mod"] / 8.0
        hp.drop(columns="heart_mod").sort_values("stay_id").to_parquet(d / "predictions.parquet", index=False)
        write_json(d / "meta.json", {"run": f"heart_mod_{h}", "variant": "heart_mod", "horizon": h, "seed": 0})
        dist = heart["heart_mod"].value_counts().sort_index()
        log.info("%s: tools=%d columns; ECG available for %d/%d stays; modified HEART distribution %s", h,
                 T.shape[1] - 1, int(avail.sum()), len(c), {int(k): int(v) for k, v in dist.items()})


if __name__ == "__main__":
    main()
