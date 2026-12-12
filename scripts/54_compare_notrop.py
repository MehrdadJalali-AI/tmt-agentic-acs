#!/usr/bin/env python
"""Step 54 (CPU server): compare models WITH and WITHOUT troponin inputs at T3 (post-hoc sensitivity analysis).

TMT: seed ensemble of the notrop runs vs. the main runs with the same seeds; gradient boosting and logistic regression
with vs. without troponin. Platt on calib, patient-level bootstrap, paired AUPRC differences.

  python scripts/54_compare_notrop.py
Output (aggregate, under the MAIN run tag so that the export picks it up):
  results/main/notrop_sensitivity/notrop_<split>.csv/.tex
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk import report as R  # noqa: E402
from acsrisk.common import Paths, base_parser, config_from_args, setup_logging  # noqa: E402


def platt(pred: pd.DataFrame) -> np.ndarray:
    cal = (pred["split"] == "calib").to_numpy()
    x = M.logit(pred["p_joint"].to_numpy())
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[cal].reshape(-1, 1), pred.loc[cal, "y"])
    return lr.predict_proba(x.reshape(-1, 1))[:, 1]


def ens(files):
    files = [f for f in files if f.exists()]
    if not files:
        return None, 0
    base = pd.read_parquet(files[0]).sort_values("stay_id").reset_index(drop=True)
    base["p"] = np.mean([platt(pd.read_parquet(f).sort_values("stay_id").reset_index(drop=True)) for f in files], 0)
    return base, len(files)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--horizon", default="T3")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("54_compare_notrop", cfg, paths)
    h = args.horizon
    R_main, R_nt = paths.results, paths.results.parent / "notrop"
    seeds = [s for s in cfg["project"]["seeds"] if (R_nt / "runs" / f"main_{h}_s{s}" / "predictions.parquet").exists()]
    if not seeds:
        raise SystemExit("no notrop TMT runs found — run: bash scripts/run_extras2.sh notrop-train")
    models = {
        "TMT with troponin": ens([R_main / "runs" / f"main_{h}_s{s}" / "predictions.parquet" for s in seeds]),
        "TMT without troponin": ens([R_nt / "runs" / f"main_{h}_s{s}" / "predictions.parquet" for s in seeds]),
        "Gradient boosting with troponin": ens([R_main / "baselines" / f"gbm_{h}" / "predictions.parquet"]),
        "Gradient boosting without troponin": ens([R_nt / "baselines" / f"gbm_{h}" / "predictions.parquet"]),
        "Logistic regression with troponin": ens([R_main / "baselines" / f"logreg_{h}" / "predictions.parquet"]),
        "Logistic regression without troponin": ens([R_nt / "baselines" / f"logreg_{h}" / "predictions.parquet"]),
    }
    models = {k: v for k, v in models.items() if v[0] is not None}
    ref = next(iter(models.values()))[0]
    out = paths.results / "notrop_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    for sp in ("val", "test", "test_temporal"):
        m = (ref["split"] == sp).to_numpy()
        y, g = ref["y"].to_numpy()[m].astype(int), ref["subject_id"].to_numpy()[m]
        P = {k: d["p"].to_numpy()[m] for k, (d, _) in models.items()}
        boot = M.cluster_bootstrap(y, P, g, args.n_boot, 5, lambda a, b: M.average_precision_score(a, b))
        rows = []
        for k, p in P.items():
            lo, hi = M.ci(boot[k])
            pair = k.replace("without", "with") if "without" in k else None
            d = dl = dh = np.nan
            if pair in P:
                d = M.average_precision_score(y, p) - M.average_precision_score(y, P[pair])
                dl, dh = M.ci(boot[k] - boot[pair])
            rows.append({"split": sp, "horizon": h, "model": k, "seeds": models[k][1], "n": int(m.sum()),
                         "acs": int(y.sum()), "auroc": M.roc_auc_score(y, p), "auprc": M.average_precision_score(y, p),
                         "auprc_lo": lo, "auprc_hi": hi, "delta_vs_with_troponin": d, "delta_lo": dl, "delta_hi": dh})
        df = pd.DataFrame(rows)
        df.to_csv(out / f"notrop_{sp}.csv", index=False)
        show = pd.DataFrame({"Model": df.model, "AUROC": df.auroc.map("{:.3f}".format),
                             "AUPRC (95% CI)": [f"{a:.3f} ({l:.3f}--{u:.3f})" for a, l, u in zip(df.auprc, df.auprc_lo, df.auprc_hi)],
                             "Delta vs with troponin (95% CI)": ["--" if not np.isfinite(a) else f"{a:+.3f} ({l:+.3f}, {u:+.3f})"
                                                                for a, l, u in zip(df.delta_vs_with_troponin, df.delta_lo, df.delta_hi)]})
        R.latex_table(show, f"Models with and without troponin inputs at {h} ({sp}; post-hoc sensitivity analysis).",
                      f"tab:notrop_{sp}", out / f"notrop_{sp}.tex")
        log.info("%s:\n%s", sp, df[["model", "auroc", "auprc", "delta_vs_with_troponin", "delta_lo", "delta_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
