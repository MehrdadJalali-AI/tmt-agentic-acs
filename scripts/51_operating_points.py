#!/usr/bin/env python
"""Step 51 (CPU server): threshold-based metrics requested in the proposal (F1-score, accuracy) for the TMT and baselines.

Uses the stored predictions only (no retraining). Same recipe as scripts/20_evaluate.py: every run Platt-calibrated
on `calib`, the 5 TMT seeds averaged; thresholds chosen on `val` and applied unchanged to the test sets.
Thresholds: rule-out (sensitivity >= 0.99), rule-in (specificity >= 0.95), Youden-optimal and F1-optimal (both on val).

  python scripts/51_operating_points.py
Output: results/<run_tag>/operating_points/operating_points.csv/.tex  (+ per split)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk import report as R  # noqa: E402
from acsrisk.common import Paths, base_parser, config_from_args, setup_logging  # noqa: E402

MODELS = {"TMT (full)": ("runs", "main"), "Gradient boosting": ("baselines", "gbm"),
          "Logistic regression": ("baselines", "logreg"), "Troponin rule": ("baselines", "troponin_rule")}


def platt(pred: pd.DataFrame) -> np.ndarray:
    cal = (pred["split"] == "calib").to_numpy()
    x = M.logit(pred["p_joint"].to_numpy())
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[cal].reshape(-1, 1), pred.loc[cal, "y"])
    return lr.predict_proba(x.reshape(-1, 1))[:, 1]


def load(paths: Paths, kind: str, name: str, h: str, seeds):
    if kind == "runs":
        files = [paths.results / "runs" / f"{name}_{h}_s{s}" / "predictions.parquet" for s in seeds]
    else:
        files = [paths.results / "baselines" / f"{name}_{h}" / "predictions.parquet"]
    files = [f for f in files if f.exists()]
    if not files:
        return None
    base = pd.read_parquet(files[0]).sort_values("stay_id").reset_index(drop=True)
    ps = [platt(pd.read_parquet(f).sort_values("stay_id").reset_index(drop=True)) for f in files]
    base["p"] = np.mean(ps, axis=0)
    return base


def counts(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    ppv = tp / (tp + fp) if tp + fp else np.nan; npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "f1": f1,
            "accuracy": (tp + tn) / len(y), "balanced_accuracy": (sens + spec) / 2,
            "flagged_positive_pct": 100 * pred.mean(), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("51_operating_points", cfg, paths)
    out = paths.results / "operating_points"
    out.mkdir(parents=True, exist_ok=True)
    op = cfg["eval"]["operating_points"]
    rows = []
    for h in cfg["cohort"]["horizons"]:
        for mname, (kind, name) in MODELS.items():
            d = load(paths, kind, name, h, cfg["project"]["seeds"])
            if d is None:
                log.warning("%s %s: predictions missing", mname, h)
                continue
            y, p, sp = d["y"].to_numpy().astype(int), d["p"].to_numpy(), d["split"].to_numpy()
            v = sp == "val"
            fpr, tpr, thr = roc_curve(y[v], p[v])
            prec, rec, thr2 = precision_recall_curve(y[v], p[v])
            f1v = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
            th = {"Rule-out (sens >= 0.99)": M.threshold_for_sensitivity(y[v], p[v], op["rule_out_sensitivity"]),
                  "Rule-in (spec >= 0.95)": M.threshold_for_specificity(y[v], p[v], op["rule_in_specificity"]),
                  "Youden-optimal": float(thr[np.argmax(tpr - fpr)]),
                  "F1-optimal": float(thr2[np.nanargmax(f1v)])}
            for s in ("val", "test", "test_temporal"):
                m = sp == s
                if m.sum() == 0:
                    continue
                for tname, t in th.items():
                    if not np.isfinite(t):
                        continue
                    r = counts(y[m], p[m], t)
                    bt = M.cluster_bootstrap(y[m], {"f1": p[m]}, d["subject_id"].to_numpy()[m], args.n_boot, 11,
                                             lambda a, b, t=t: counts(a, b, t)["f1"])
                    lo, hi = M.ci(bt["f1"])
                    rows.append({"horizon": h, "split": s, "model": mname, "threshold_rule": tname,
                                 "threshold": t, **r, "f1_lo": lo, "f1_hi": hi})
    df = pd.DataFrame(rows)
    df.to_csv(out / "operating_points.csv", index=False)
    for s in df.split.unique():
        d = df[df.split == s]
        show = pd.DataFrame({"Horizon": d.horizon, "Model": d.model, "Threshold": d.threshold_rule,
                             "Sens.": d.sensitivity.map("{:.3f}".format), "Spec.": d.specificity.map("{:.3f}".format),
                             "PPV": d.ppv.map("{:.3f}".format), "NPV": d.npv.map("{:.3f}".format),
                             "F1 (95% CI)": [f"{a:.3f} ({l:.3f}--{u:.3f})" for a, l, u in zip(d.f1, d.f1_lo, d.f1_hi)],
                             "Accuracy": d.accuracy.map("{:.3f}".format)})
        show.to_csv(out / f"operating_points_{s}.csv", index=False)
        R.latex_table(show, f"Threshold-based metrics ({s}); thresholds chosen on the validation split.",
                      f"tab:operating_points_{s}", out / f"operating_points_{s}.tex")
    log.info("test, T3:\n%s", df[(df.split == "test") & (df.horizon == "T3")][
        ["model", "threshold_rule", "sensitivity", "specificity", "ppv", "npv", "f1", "accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()
