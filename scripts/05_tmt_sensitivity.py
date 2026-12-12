#!/usr/bin/env python
"""Step 05 (CPU): POST-HOC sensitivity analyses of the already-finished TMT evaluation (no retraining).

Addresses the validation-audit issues (cohort eligibility using information up to 3 h, index ECG after T1,
ED departure before T3). Uses the saved predictions of every run; the test splits were already opened
once, so everything here is reported as exploratory / post-hoc.

Subsets (applied per horizon):
  all                     the pre-registered cohort
  chest_pain_only         eligibility by chief complaint only (no troponin-based inclusion)
  index_ecg_by_T1         index ECG recorded no later than T1 (60 min after arrival)
  in_ed_at_T3             still in the ED at T3 (outtime >= T3)
  strict                  all three restrictions together
Also writes input availability at each horizon (stays with >= 1 troponin / any lab available).
Outputs: results/<run_tag>/agents/tmt_sensitivity/{sensitivity_<split>.csv,.tex, availability.csv}
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk import report as R  # noqa: E402
from acsrisk.agents import agent_config, agent_dir, agent_parser  # noqa: E402
from acsrisk.common import Paths, read_json, setup_logging  # noqa: E402

MODELS = {"main": "TMT (full)", "gbm": "Gradient boosting", "logreg": "Logistic regression"}


def ensemble_preds(paths: Paths, variant: str, horizon: str) -> pd.DataFrame | None:
    dirs = [d for kind in ("runs", "baselines") for d in (paths.results / kind).glob(f"{variant}_{horizon}*")
            if (d / "predictions.parquet").exists() and read_json(d / "meta.json")["variant"] == variant]
    if not dirs:
        return None
    frames = [pd.read_parquet(d / "predictions.parquet").sort_values("stay_id").reset_index(drop=True) for d in dirs]
    out = frames[0][["stay_id", "subject_id", "split", "y"]].copy()
    out["p"] = np.mean([f["p_joint"].to_numpy() for f in frames], axis=0)
    return out


def main():
    ap = agent_parser(__doc__)
    ap.add_argument("--splits", nargs="+", default=["val", "test", "test_temporal"])
    args = ap.parse_args()
    cfg = agent_config(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("05_tmt_sensitivity", cfg, paths)
    out = agent_dir(cfg, paths) / "tmt_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    log.warning("POST-HOC analysis: the test splits were already evaluated once; report as exploratory.")
    c = pd.read_parquet(paths.processed / "cohort_final.parquet")
    subsets = {
        "all": np.ones(len(c), bool),
        "chest_pain_only": c["cc_chest_pain"].astype(bool).to_numpy(),
        "index_ecg_by_T1": (c["t_ecg_index"] <= c["T1"]).to_numpy(),
        "in_ed_at_T3": (c["outtime"] >= c["T3"]).to_numpy(),
    }
    subsets["strict"] = subsets["chest_pain_only"] & subsets["index_ecg_by_T1"] & subsets["in_ed_at_T3"]
    keep = {k: set(c.loc[v, "stay_id"]) for k, v in subsets.items()}

    avail = []
    for h in cfg["cohort"]["horizons"]:
        ev = pd.read_parquet(paths.processed / f"events_{h}.parquet", columns=["stay_id", "item", "source", "is_hist"])
        cur = ev[(ev["source"] == "lab") & (ev["is_hist"] == 0)]
        for s in ("val", "test", "test_temporal"):
            ids = set(c.loc[c["split"] == s, "stay_id"])
            avail.append({"horizon": h, "split": s, "stays": len(ids),
                          "with_troponin": len(ids & set(cur.loc[cur["item"] == "troponin_t", "stay_id"])),
                          "with_any_current_lab": len(ids & set(cur["stay_id"]))})
    pd.DataFrame(avail).to_csv(out / "availability.csv", index=False)

    for split in args.splits:
        rows = []
        for h in cfg["cohort"]["horizons"]:
            preds = {k: ensemble_preds(paths, k, h) for k in MODELS}
            preds = {k: v for k, v in preds.items() if v is not None}
            if "main" not in preds:
                continue
            for sname, ids in keep.items():
                if sname == "in_ed_at_T3" and h != "T3":
                    continue
                base = preds["main"]
                m = (base["split"] == split).to_numpy() & base["stay_id"].isin(ids).to_numpy()
                y, g = base["y"].to_numpy()[m], base["subject_id"].to_numpy()[m]
                if m.sum() == 0 or y.sum() < 10:
                    continue
                P = {k: v["p"].to_numpy()[m] for k, v in preds.items()}
                boot = M.cluster_bootstrap(y, P, g, cfg["eval"]["bootstrap_n"], 3,
                                           lambda a, b: M.average_precision_score(a, b))
                for k in P:
                    lo, hi = M.ci(boot[k])
                    d_lo, d_hi = M.ci(boot["main"] - boot[k]) if k != "main" else (np.nan, np.nan)
                    rows.append({"split": split, "horizon": h, "subset": sname, "model": MODELS[k], "n": int(m.sum()),
                                 "acs": int(y.sum()), "auroc": M.roc_auc_score(y, P[k]),
                                 "auprc": M.average_precision_score(y, P[k]), "auprc_lo": lo, "auprc_hi": hi,
                                 "tmt_minus_model_auprc": (M.average_precision_score(y, P["main"]) -
                                                           M.average_precision_score(y, P[k])) if k != "main" else np.nan,
                                 "delta_lo": d_lo, "delta_hi": d_hi})
        df = pd.DataFrame(rows)
        df.to_csv(out / f"sensitivity_{split}.csv", index=False)
        if len(df):
            tex = df.assign(**{"AUPRC (95% CI)": [R.fmt_ci(a, b, c_) for a, b, c_ in zip(df.auprc, df.auprc_lo, df.auprc_hi)],
                               "AUROC": df.auroc.map(R.fmt),
                               "TMT minus model (95% CI)": [R.fmt_ci(a, b, c_) if np.isfinite(a) else "--"
                                                            for a, b, c_ in zip(df.tmt_minus_model_auprc, df.delta_lo, df.delta_hi)]})
            R.latex_table(tex[["horizon", "subset", "model", "n", "acs", "AUROC", "AUPRC (95% CI)", "TMT minus model (95% CI)"]],
                          f"Post-hoc sensitivity analyses ({split} split). Exploratory; not pre-registered.",
                          f"tab:sensitivity_{split}", out / f"sensitivity_{split}.tex")
        log.info("%s: %d rows -> %s", split, len(df), out / f"sensitivity_{split}.csv")
        for _, r in df[df["model"] == "TMT (full)"].iterrows():
            log.info("%s %s %-16s n=%6d acs=%5d AUROC %.3f AUPRC %.3f", split, r.horizon, r.subset, r.n, r.acs, r.auroc, r.auprc)


if __name__ == "__main__":
    main()
