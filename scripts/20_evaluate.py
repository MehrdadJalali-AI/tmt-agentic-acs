#!/usr/bin/env python
"""Step 20 (GPU or CPU server): metrics, calibration, statistics, tables and figures for the manuscript.

  python scripts/20_evaluate.py            # development report on the VALIDATION split (repeatable)
  python scripts/20_evaluate.py --final    # ONE-TIME evaluation on test + test_temporal (pre-registered)

Procedure (docs/03 §2–4):
  * every run (TMT and baselines) is Platt-calibrated on the `calib` split
  * operating thresholds (rule-out: sensitivity >= 0.99; rule-in: specificity >= 0.95) are fixed on `val`
  * the 5 seeds of a model are averaged (seed ensemble); per-seed mean ± SD is reported too
  * 95% CIs: patient-level bootstrap; AUROC comparison: DeLong; ΔAUPRC: paired bootstrap; Holm correction
Outputs: results/<run_tag>/<split>/{tables/*.csv,*.tex, figures/*.pdf|png, snippets.tex, metrics.json}
--final refuses to run twice (results/<run_tag>/final/LOCK) unless --force.
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk import report as R  # noqa: E402
from acsrisk.common import Paths, base_parser, config_from_args, read_json, setup_logging, write_json  # noqa: E402

PRETTY = {"main": "TMT (full)", "no_time": "w/o time encoding", "no_cross": "w/o cross-attention",
          "no_prior": "w/o prior ECGs", "no_moddrop": "w/o modality dropout", "ecg_only": "ECG only",
          "clin_only": "Clinical only", "lab_only": "Laboratory only", "ecg_clin": "ECG + clinical",
          "ecg_lab": "ECG + laboratory", "clin_lab": "Clinical + laboratory", "troponin_rule": "Troponin rule",
          "logreg": "Logistic regression", "gbm": "Gradient boosting"}


def load_runs(paths: Paths) -> list[dict]:
    runs = []
    for kind in ("runs", "baselines"):
        for d in sorted((paths.results / kind).glob("*")):
            if (d / "predictions.parquet").exists():
                meta = read_json(d / "meta.json")
                runs.append({**meta, "kind": kind, "pred": pd.read_parquet(d / "predictions.parquet")})
    return runs


def platt(pred: pd.DataFrame, col: str = "p_joint") -> np.ndarray:
    cal = pred["split"] == "calib"
    x = M.logit(pred[col].to_numpy())
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[cal.to_numpy()].reshape(-1, 1), pred.loc[cal, "y"])
    return lr.predict_proba(x.reshape(-1, 1))[:, 1]


def race_group(s: pd.Series) -> pd.Series:
    s = s.fillna("").str.upper()
    out = pd.Series("Other/unknown", index=s.index)
    for key, name in (("WHITE", "White"), ("BLACK", "Black"), ("ASIAN", "Asian"), ("HISPANIC", "Hispanic/Latino")):
        out[s.str.contains(key)] = name
    return out


def table1(c: pd.DataFrame, static: pd.DataFrame, labsum: pd.DataFrame, min_cell: int) -> pd.DataFrame:
    d = c.merge(static, on="stay_id", how="left").merge(labsum, on="stay_id", how="left")
    groups = {"All": d, "ACS": d[d.label_acs == 1], "No ACS": d[d.label_acs == 0]}

    def cnt(g, mask):
        k = int(mask.sum())
        return f"<{min_cell}" if 0 < k < min_cell else f"{k} ({100 * k / max(len(g), 1):.1f})"

    def med(g, col):
        v = g[col].dropna()
        return "--" if len(v) < min_cell else f"{v.median():.1f} [{v.quantile(.25):.1f}--{v.quantile(.75):.1f}]"

    rows = [("Stays, n", {k: str(len(g)) for k, g in groups.items()}),
            ("Patients, n", {k: str(g.subject_id.nunique()) for k, g in groups.items()}),
            ("Age, median [IQR]", {k: med(g, "age_x" if "age_x" in g else "age") for k, g in groups.items()}),
            ("Male sex, n (%)", {k: cnt(g, g["sex"] == "M") for k, g in groups.items()})]
    for col, name in (("acuity", "Triage acuity (ESI)"), ("triage_heartrate", "Heart rate, /min"),
                      ("triage_sbp", "Systolic BP, mmHg"), ("trop_first", "First troponin T, ng/mL")):
        if col in d:
            rows.append((f"{name}, median [IQR]", {k: med(g, col) for k, g in groups.items()}))
    for col in [c for c in d.columns if c.startswith("hx_")]:
        rows.append((col[3:].replace("_", " ").capitalize() + ", n (%)", {k: cnt(g, g[col] == 1) for k, g in groups.items()}))
    rows.append(("STEMI (ICD), n (%)", {k: cnt(g, g.label_stemi == 1) for k, g in groups.items()}))
    rows.append(("30-day MACE, n (%)", {k: cnt(g, g.label_mace30 == 1) for k, g in groups.items()}))
    return pd.DataFrame([{"Characteristic": n, **v} for n, v in rows])


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("20_evaluate" + ("_final" if args.final else ""), cfg, paths)
    ev = cfg["eval"]
    eval_splits = ["test", "test_temporal"] if args.final else ["val"]
    lock = paths.results / "final" / "LOCK"
    if args.final:
        if lock.exists() and not args.force:
            log.error("final evaluation already done (%s). Refusing to re-open the test set.", lock)
            sys.exit(1)
        prereg = Path(__file__).resolve().parents[1] / "PREREGISTRATION.md"
        if "____" in prereg.read_text(encoding="utf-8"):
            log.error("PREREGISTRATION.md still has blanks (____). Fill it in before the one-time test evaluation.")
            sys.exit(1)

    runs = load_runs(paths)
    if not runs:
        log.error("no finished runs found in %s", paths.results)
        sys.exit(1)
    log.info("found %d runs", len(runs))
    cohort = pd.read_parquet(paths.processed / "cohort_final.parquet")

    # ---------- calibrate each run, thresholds on val, collect per model (= variant x horizon)
    models: dict[str, dict] = {}
    per_seed = []
    for r in runs:
        pred = r["pred"].sort_values("stay_id").reset_index(drop=True)
        pc = platt(pred)
        key = f"{r['variant']}_{r['horizon']}"
        m = models.setdefault(key, {"variant": r["variant"], "horizon": r["horizon"], "kind": r["kind"],
                                    "base": pred[["stay_id", "subject_id", "split", "y"]], "p": [], "aux": []})
        m["p"].append(pc)
        if r["kind"] == "runs":
            m["aux"].append(pred[["p_ecg", "p_clin", "p_lab"]].to_numpy())
        for s in eval_splits:
            msk = (pred["split"] == s).to_numpy()
            if msk.any() and 0 < pred.loc[msk, "y"].sum() < msk.sum():
                pm = M.point_metrics(pred.loc[msk, "y"].to_numpy(), pc[msk])
                per_seed.append({"model": key, "seed": r["seed"], "split": s, "auroc": pm["auroc"], "auprc": pm["auprc"]})
    for key, m in models.items():
        m["p"] = np.mean(m["p"], axis=0)
        val = (m["base"]["split"] == "val").to_numpy()
        y = m["base"]["y"].to_numpy()
        op = ev["operating_points"]
        m["thr"] = {"ruleout": M.threshold_for_sensitivity(y[val], m["p"][val], op["rule_out_sensitivity"]),
                    "rulein": M.threshold_for_specificity(y[val], m["p"][val], op["rule_in_specificity"])}
    seed_df = pd.DataFrame(per_seed)

    for split in eval_splits:
        out = paths.results / split
        (out / "tables").mkdir(parents=True, exist_ok=True)
        macros, rows, results = {}, [], {}
        horizons = sorted({m["horizon"] for m in models.values()})
        for h in horizons:
            keys = [k for k, m in models.items() if m["horizon"] == h]
            base = models[keys[0]]["base"]
            for k in keys:
                if not np.array_equal(models[k]["base"]["stay_id"].to_numpy(), base["stay_id"].to_numpy()):
                    raise AssertionError(f"{k}: prediction rows do not match the cohort")
            msk = (base["split"] == split).to_numpy()
            if not msk.any():
                log.warning("split %s empty", split)
                continue
            y = base["y"].to_numpy()[msk]
            groups = base["subject_id"].to_numpy()[msk]
            preds = {k: models[k]["p"][msk] for k in keys}
            boot = {name: M.cluster_bootstrap(y, preds, groups, ev["bootstrap_n"], 7, fn)
                    for name, fn in (("auroc", lambda a, b: M.roc_auc_score(a, b)),
                                     ("auprc", lambda a, b: M.average_precision_score(a, b)),
                                     ("brier", lambda a, b: float(np.mean((b - a) ** 2))))}
            for k in keys:
                pm = M.point_metrics(y, preds[k], models[k]["thr"], ev["ece_bins"])
                for stat in ("auroc", "auprc", "brier"):
                    pm[f"{stat}_lo"], pm[f"{stat}_hi"] = M.ci(boot[stat][k])
                sd = seed_df[(seed_df.model == k) & (seed_df.split == split)]
                pm["n_seeds"] = int(len(sd))
                pm["auprc_seed_mean"], pm["auprc_seed_sd"] = float(sd.auprc.mean()), float(sd.auprc.std())
                results[k] = pm
                mv = models[k]["variant"]
                rows.append({"Horizon": h, "Model": PRETTY.get(mv, mv),
                             "AUROC (95% CI)": R.fmt_ci(pm["auroc"], pm["auroc_lo"], pm["auroc_hi"]),
                             "AUPRC (95% CI)": R.fmt_ci(pm["auprc"], pm["auprc_lo"], pm["auprc_hi"]),
                             "AUPRC seeds mean±SD": f"{R.fmt(pm['auprc_seed_mean'])}±{R.fmt(pm['auprc_seed_sd'])}"
                             if pm["n_seeds"] > 1 else "--",
                             "Brier": R.fmt(pm["brier"]), "Slope": R.fmt(pm["calib_slope"], 2),
                             "Rule-out NPV": R.fmt(pm.get("ruleout_npv")), "Rule-out sens": R.fmt(pm.get("ruleout_sens")),
                             "Ruled out %": R.fmt(100 * (1 - pm.get("ruleout_frac_positive", np.nan)), 1),
                             "Rule-in PPV": R.fmt(pm.get("rulein_ppv")), "Rule-in spec": R.fmt(pm.get("rulein_spec"))})
                for stat in ("auroc", "auprc", "brier"):
                    macros[R.macro_name(k, stat)] = R.fmt_ci(pm[stat], pm[f"{stat}_lo"], pm[f"{stat}_hi"])

            ref = f"{ev['main_model']}_{h}"
            if ref in preds:
                comp = []
                dboot = M.cluster_bootstrap(y, {k: preds[k] for k in keys}, groups, ev["bootstrap_n"], 11,
                                            lambda a, b: M.average_precision_score(a, b))
                for k in keys:
                    if k == ref:
                        continue
                    d = dboot[ref] - dboot[k]
                    lo, hi = M.ci(d)
                    comp.append({"model": PRETTY.get(models[k]["variant"], k), "key": k,
                                 "delta": results[ref]["auprc"] - results[k]["auprc"], "lo": -hi, "hi": -lo,
                                 "p_delong": M.delong_test(y, preds[ref], preds[k])})
                if comp:
                    cdf = pd.DataFrame(comp)
                    cdf["delta"] = -cdf["delta"]                     # other minus full model
                    cdf["p_holm"] = cdf["key"].map(M.holm(dict(zip(cdf["key"], cdf["p_delong"]))))
                    cdf.to_csv(out / "tables" / f"comparisons_{h}.csv", index=False)
                    tex = cdf.assign(**{"Delta AUPRC (95% CI)": [R.fmt_ci(a, b, c) for a, b, c in
                                                                 zip(cdf.delta, cdf.lo, cdf.hi)],
                                        "DeLong p (Holm)": [R.fmt(v, 4) for v in cdf.p_holm]})
                    R.latex_table(tex[["model", "Delta AUPRC (95% CI)", "DeLong p (Holm)"]].rename(columns={"model": "Model"}),
                                  f"Comparison with the full model at {h} ({split} split). Delta = model minus full model.",
                                  f"tab:comparison_{h}_{split}", out / "tables" / f"comparisons_{h}.tex")
                    R.forest_figure(cdf[["model", "delta", "lo", "hi"]], out / "figures" / f"forest_{h}",
                                    f"Ablations and baselines vs full model ({h})")
                order = ["main", "gbm", "logreg", "troponin_rule", "ecg_only"]
                show = {PRETTY[v]: preds[f"{v}_{h}"] for v in order if f"{v}_{h}" in preds}
                R.roc_pr_figure(y, show, out / "figures" / f"roc_pr_{h}", f"{h} ({split})")
                R.calibration_figure(y, show, out / "figures" / f"calibration_{h}", f"Calibration {h}")
                R.dca_figure(y, show, out / "figures" / f"dca_{h}", ev["dca_thresholds"], f"Decision curve {h}")

                if models[ref]["aux"]:
                    aux = np.mean(models[ref]["aux"], axis=0)[msk]
                    arows = [{"Head": name, "AUROC": R.fmt(M.roc_auc_score(y, aux[:, i])),
                              "AUPRC": R.fmt(M.average_precision_score(y, aux[:, i]))}
                             for i, name in enumerate(["ECG", "Clinical", "Laboratory"])]
                    pd.DataFrame(arows).to_csv(out / "tables" / f"modality_heads_{h}.csv", index=False)

                # subgroups for the full model
                sub = base[msk].merge(cohort[["stay_id", "sex", "age", "race"]], on="stay_id", how="left")
                st = pd.read_parquet(paths.processed / f"static_{h}.parquet")[["stay_id", "hx_ckd"]]
                sub = sub.merge(st, on="stay_id", how="left")
                sub["age_band"] = pd.cut(sub["age"], ev["age_bands"], right=False).astype(str)
                sub["race_group"] = race_group(sub["race"])
                sub["ckd"] = np.where(sub["hx_ckd"] == 1, "CKD", "No CKD")
                srows = []
                p_ref = preds[ref]
                for col in ("sex", "age_band", "race_group", "ckd"):
                    for g, idx in sub.groupby(col).indices.items():
                        yy, pp = y[idx], p_ref[idx]
                        if yy.sum() < ev["min_cell"] or (len(yy) - yy.sum()) < ev["min_cell"]:
                            srows.append({"Subgroup": col, "Level": g, "n": len(yy), "ACS": f"<{ev['min_cell']}",
                                          "AUROC": "--", "AUPRC": "--", "Slope": "--"})
                            continue
                        pm = M.point_metrics(yy, pp)
                        srows.append({"Subgroup": col, "Level": g, "n": len(yy), "ACS": int(yy.sum()),
                                      "AUROC": R.fmt(pm["auroc"]), "AUPRC": R.fmt(pm["auprc"]),
                                      "Slope": R.fmt(pm["calib_slope"], 2)})
                sdf = pd.DataFrame(srows)
                sdf.to_csv(out / "tables" / f"subgroups_{h}.csv", index=False)
                R.latex_table(sdf, f"Subgroup performance of the full model at {h} ({split} split).",
                              f"tab:subgroups_{h}_{split}", out / "tables" / f"subgroups_{h}.tex")

        main_df = pd.DataFrame(rows)
        main_df.to_csv(out / "tables" / "main_results.csv", index=False)
        cols = ["Horizon", "Model", "AUROC (95% CI)", "AUPRC (95% CI)", "Brier", "Slope", "Rule-out NPV", "Ruled out %",
                "Rule-in PPV"]
        R.latex_table(main_df[cols], f"Discrimination, calibration and operating points ({split} split). "
                      "Thresholds fixed on the validation split; 95\\% CIs from a patient-level bootstrap.",
                      f"tab:main_{split}", out / "tables" / "main_results.tex")
        R.write_macros(macros, out / "snippets.tex")
        write_json(out / "metrics.json", results)
        log.info("%s: wrote %d model results to %s", split, len(results), out)
        for k, pm in sorted(results.items()):
            log.info("%-28s AUROC %.3f AUPRC %.3f Brier %.4f", k, pm["auroc"], pm["auprc"], pm["brier"])

    # ---------- cohort tables (no outcome evaluation; safe in any mode)
    tdir = paths.results / "tables"
    h_last = list(cfg["cohort"]["horizons"])[-1]
    t1 = table1(cohort, pd.read_parquet(paths.processed / f"static_{h_last}.parquet").drop(columns=["age"]),
                pd.read_parquet(paths.processed / f"labsum_{h_last}.parquet"), ev["min_cell"])
    t1.to_csv(tdir / "table1.csv", index=False)
    R.latex_table(t1, f"Characteristics of the study cohort by ACS status (features available at {h_last}).",
                  "tab:table1", tdir / "table1.tex", "lccc")
    flow = pd.read_csv(paths.processed / "cohort_flow.csv")
    R.latex_table(flow, "Cohort selection (CONSORT-style flow).", "tab:flow", tdir / "cohort_flow.tex", "lcc")
    if args.final:
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(f"final evaluation run at {datetime.now().isoformat()}\n")
        log.info("final evaluation locked: %s", lock)


if __name__ == "__main__":
    main()
