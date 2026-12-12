#!/usr/bin/env python
"""Step 15 (CPU server): baselines from docs/03 E1 (a, c) on the same cohort, splits and horizons.

  troponin_rule  : max troponin / ULN available at T (no troponin -> 0)
  logreg         : L2 logistic regression on tabular features (static + last value per lab/vital
                   + troponin summary + index-ECG machine measurements); C tuned on val
  gbm            : sklearn HistGradientBoosting on the same features; tuned on val
Outputs: results/<run_tag>/baselines/<model>_<horizon>/predictions.parquet (same format as 10_train)
ECG-only CNN / ECG-FM / early-late fusion baselines (E1 d–h) are covered by the TMT ablations
(ecg_only, ...) — see README TODO for ECG-FM.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from acsrisk.common import Paths, base_parser, config_from_args, set_seed, setup_logging, write_json  # noqa: E402
from acsrisk.mimic import MM_COLS  # noqa: E402


def features(paths: Paths, horizon: str, cohort: pd.DataFrame) -> pd.DataFrame:
    st = pd.read_parquet(paths.processed / f"static_{horizon}.parquet")
    ls = pd.read_parquet(paths.processed / f"labsum_{horizon}.parquet")
    ev = pd.read_parquet(paths.processed / f"events_{horizon}.parquet")
    last = (ev[ev["is_hist"] == 0].sort_values("dt_hours").groupby(["stay_id", "item"])["value"].first()
            .unstack().add_prefix("last_"))
    eidx = pd.read_parquet(paths.processed / "ecg_index.parquet")[["study_id", *MM_COLS]]
    ecg = cohort[["stay_id", "index_study_id"]].merge(eidx, left_on="index_study_id", right_on="study_id",
                                                      how="left").drop(columns=["index_study_id", "study_id"])
    X = (cohort[["stay_id"]].merge(st, on="stay_id", how="left").merge(ls, on="stay_id", how="left")
         .merge(last, left_on="stay_id", right_index=True, how="left").merge(ecg, on="stay_id", how="left"))
    return X.set_index("stay_id")


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("15_baselines", cfg, paths)
    set_seed(cfg["splits"]["seed"])
    c = pd.read_parquet(paths.processed / "cohort_final.parquet").sort_values("stay_id").reset_index(drop=True)
    y = c[cfg["train"]["label"]].to_numpy()
    tr = (c["split"] == "train").to_numpy()
    va = (c["split"] == "val").to_numpy()
    for h in cfg["train"]["horizons"]:
        X = features(paths, h, c).loc[c["stay_id"]]
        X = X.loc[:, X[tr].notna().any()]                         # drop all-missing-in-train columns
        log.info("%s: %d baseline features", h, X.shape[1])
        scores = {"troponin_rule": X.get("trop_max_over_uln", pd.Series(0.0, index=X.index)).fillna(0.0).to_numpy()}
        best = (None, -1, None)
        for C in (0.01, 0.1, 1.0):
            m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                              LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
            m.fit(X[tr], y[tr])
            ap = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
            if ap > best[1]:
                best = (C, ap, m)
        log.info("%s logreg: best C=%s val AUPRC=%.4f", h, best[0], best[1])
        scores["logreg"] = best[2].predict_proba(X)[:, 1]
        best = (None, -1, None)
        for lr, leaves in ((0.05, 15), (0.05, 31), (0.1, 31)):
            m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=500,
                                               early_stopping=True, validation_fraction=0.1,
                                               class_weight="balanced", random_state=cfg["splits"]["seed"])
            m.fit(X[tr], y[tr])
            ap = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
            if ap > best[1]:
                best = ((lr, leaves), ap, m)
        log.info("%s gbm: best %s val AUPRC=%.4f", h, best[0], best[1])
        scores["gbm"] = best[2].predict_proba(X)[:, 1]
        for name, s in scores.items():
            out = paths.results / "baselines" / f"{name}_{h}"
            out.mkdir(parents=True, exist_ok=True)
            p = np.clip(s / (np.nanmax(s[tr]) + 1e-9), 0, 1) if name == "troponin_rule" else s  # scale from train only
            pd.DataFrame({"stay_id": c["stay_id"], "subject_id": c["subject_id"], "split": c["split"], "y": y,
                          "p_joint": p}).to_parquet(out / "predictions.parquet", index=False)
            write_json(out / "meta.json", {"run": f"{name}_{h}", "variant": name, "horizon": h, "seed": 0})


if __name__ == "__main__":
    main()
