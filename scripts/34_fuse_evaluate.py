#!/usr/bin/env python
"""Step 34 (CPU): decision-level evidence fusion, calibration, deferral and evaluation (E6, E5, E1b).

Fusion variants (fitted on `select`, calibrated on `calib`, thresholds + deferral fixed on `val`):
  agents_stack      logistic stacking of [logit p_m, u_m, available_m] of the three agents
  agents_gated      uncertainty-gated pooling of agent logits (alpha tuned on select)
  agents_plus_tmt   agents_stack + full-TMT joint logit
  tmt_only          full-TMT joint probability, same calibration (reference)
Deferral: cases whose availability-weighted agent uncertainty exceeds the val quantile for
fusion.deferral_coverage (default 90%) are flagged "repeat testing / clinician review".
Also evaluates the modified HEART baseline (History component unavailable).

  python scripts/34_fuse_evaluate.py            # validation report (repeatable)
  python scripts/34_fuse_evaluate.py --final    # ONE-TIME test + test_temporal evaluation (lock)
Outputs: results/<run_tag>/agents/fusion/<split>/..., fused_<T>.parquet (used by the reasoning layer)
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk import report as R  # noqa: E402
from acsrisk.agents import MODS, agent_config, agent_dir, agent_parser  # noqa: E402
from acsrisk.agents import fusion as FU  # noqa: E402
from acsrisk.common import Paths, setup_logging, write_json  # noqa: E402

PRETTY = {"agents_stack": "Agents (stacking)", "agents_gated": "Agents (uncertainty-gated)",
          "agents_plus_tmt": "Agents + TMT", "tmt_only": "TMT (full)", "heart_mod": "Modified HEART (no History)"}


def tmt_probs(paths: Paths, h: str, stay_ids: np.ndarray, variant: str) -> np.ndarray:
    runs = sorted((paths.results / "runs").glob(f"{variant}_{h}_s*"))
    ps = []
    for d in runs:
        f = d / "predictions.parquet"
        if f.exists():
            p = pd.read_parquet(f, columns=["stay_id", "p_joint"]).set_index("stay_id")["p_joint"]
            ps.append(p.reindex(stay_ids).to_numpy())
    if not ps:
        raise FileNotFoundError(f"no {variant}_{h} predictions")
    return np.mean(ps, axis=0)


def main():
    ap = agent_parser(__doc__)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = agent_config(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("34_fuse_evaluate" + ("_final" if args.final else ""), cfg, paths)
    base = agent_dir(cfg, paths)
    lock = base / "final" / "LOCK"
    if args.final and lock.exists() and not args.force:
        log.error("agent-layer final evaluation already done (%s); refusing to re-open the test set", lock)
        sys.exit(1)
    eval_splits = ["test", "test_temporal"] if args.final else ["val"]
    ev, fcfg = cfg["eval"], cfg["fusion"]

    for h in cfg["agents"]["horizons"]:
        ao = pd.read_parquet(base / f"agent_outputs_{h}.parquet").sort_values("stay_id").reset_index(drop=True)
        y, split = ao["y"].to_numpy(), ao["split"].to_numpy()
        A = {m: {"p": np.nan_to_num(ao[f"p_{m}"].to_numpy(), nan=0.5), "u": ao[f"u_{m}"].to_numpy(),
                 "avail": ao[f"avail_{m}"].to_numpy()} for m in MODS}
        p_tmt = tmt_probs(paths, h, ao["stay_id"].to_numpy(), cfg["agents"]["tmt_reference"])
        sel, cal, val = (split == "select"), (split == "calib"), (split == "val")
        allr = np.arange(len(ao))
        raw = {"agents_stack": FU.fit_stack(A, y, sel)(allr),
               "agents_gated": FU.fit_gated(A, y, sel)(allr),
               "agents_plus_tmt": FU.fit_stack(A, y, sel, with_tmt=True, p_tmt=p_tmt)(allr),
               "tmt_only": p_tmt}
        fused, cal_kind = {}, {}
        for k, p in raw.items():
            fused[k], cal_kind[k] = FU.calibrate(p, y, cal, val)
        heart = pd.read_parquet(base / "heart" / f"heart_mod_{h}" / "predictions.parquet").set_index("stay_id")
        fused["heart_mod"] = heart["p_joint"].reindex(ao["stay_id"]).to_numpy()
        U = FU.aggregate_uncertainty(A, allr)
        u_thr = float(np.quantile(U[val], fcfg["deferral_coverage"]))
        thr = {k: {"ruleout": M.threshold_for_sensitivity(y[val], p[val], ev["operating_points"]["rule_out_sensitivity"]),
                   "rulein": M.threshold_for_specificity(y[val], p[val], ev["operating_points"]["rule_in_specificity"])}
               for k, p in fused.items()}
        d = fcfg["default"]
        cat = np.where(fused[d] < thr[d]["ruleout"], "low", np.where(fused[d] >= thr[d]["rulein"], "high", "intermediate"))
        deferred = U > u_thr
        pd.DataFrame({"stay_id": ao["stay_id"], "split": split, "y": y, "p_fused": fused[d], "U": U,
                      "risk_category": np.where(deferred, "deferred", cat), "category_if_not_deferred": cat,
                      "deferred": deferred.astype(int)}).to_parquet(base / f"fused_{h}.parquet", index=False)
        write_json(base / f"fusion_meta_{h}.json", {"calibration": cal_kind, "thresholds": thr,
                                                    "deferral_threshold_U": u_thr, "default": d})

        for s in eval_splits:
            m = split == s
            yy, g = y[m], ao["subject_id"].to_numpy()[m]
            P = {k: v[m] for k, v in fused.items()}
            boot = M.cluster_bootstrap(yy, P, g, ev["bootstrap_n"], 5, lambda a_, b_: M.average_precision_score(a_, b_))
            rows = []
            for k, p in P.items():
                pm = M.point_metrics(yy, p, thr[k], ev["ece_bins"])
                lo, hi = M.ci(boot[k])
                dl, dh = M.ci(boot[k] - boot["tmt_only"]) if k != "tmt_only" else (np.nan, np.nan)
                rows.append({"horizon": h, "model": PRETTY[k], "n": pm["n"], "acs": pm["n_pos"], "auroc": pm["auroc"],
                             "auprc": pm["auprc"], "auprc_lo": lo, "auprc_hi": hi,
                             "delta_auprc_vs_tmt": pm["auprc"] - M.average_precision_score(yy, P["tmt_only"]),
                             "delta_lo": dl, "delta_hi": dh, "brier": pm["brier"], "slope": pm["calib_slope"],
                             "ruleout_npv": pm.get("ruleout_npv"), "ruleout_sens": pm.get("ruleout_sens"),
                             "ruled_out_pct": 100 * (1 - pm.get("ruleout_frac_positive", np.nan)),
                             "p_delong_vs_tmt": M.delong_test(yy, P["tmt_only"], p) if k != "tmt_only" else np.nan})
            # selective prediction with deferral (default fusion variant)
            keep = ~deferred[m]
            pd_, yk = P[d][keep], yy[keep]
            sel_row = {"horizon": h, "split": s, "coverage": float(keep.mean()), "deferred_n": int((~keep).sum()),
                       "acs_prevalence_retained": float(yk.mean()), "acs_prevalence_deferred": float(yy[~keep].mean()) if (~keep).any() else np.nan,
                       "auroc_retained": M.roc_auc_score(yk, pd_) if 0 < yk.sum() < len(yk) else np.nan,
                       "auprc_retained": M.average_precision_score(yk, pd_) if 0 < yk.sum() < len(yk) else np.nan}
            for nm, v in M.at_threshold(yk, pd_, thr[d]["ruleout"]).items():
                sel_row[f"retained_ruleout_{nm}"] = v
            cov, risk, aurc = FU.risk_coverage(yy, P[d], U[m])
            cov2, risk2, aurc_rand = FU.risk_coverage(yy, P[d], np.random.default_rng(0).random(m.sum()))
            sel_row["aurc_agent_uncertainty"], sel_row["aurc_random_order"] = aurc, aurc_rand
            od = base / "fusion" / s
            (od / "figures").mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(rows)
            df.to_csv(od / f"fusion_{h}.csv", index=False)
            pd.DataFrame([sel_row]).to_csv(od / f"deferral_{h}.csv", index=False)
            tex = df.assign(**{"AUPRC (95% CI)": [R.fmt_ci(a_, b_, c_) for a_, b_, c_ in zip(df.auprc, df.auprc_lo, df.auprc_hi)],
                               "AUROC": df.auroc.map(R.fmt), "Brier": df.brier.map(R.fmt),
                               "Delta vs TMT (95% CI)": [R.fmt_ci(a_, b_, c_) if np.isfinite(b_) else "--"
                                                         for a_, b_, c_ in zip(df.delta_auprc_vs_tmt, df.delta_lo, df.delta_hi)],
                               "Ruled out %": df.ruled_out_pct.map(lambda v: R.fmt(v, 1))})
            R.latex_table(tex[["model", "AUROC", "AUPRC (95% CI)", "Delta vs TMT (95% CI)", "Brier", "Ruled out %"]]
                          .rename(columns={"model": "Model"}),
                          f"Agent-layer fusion at {h} ({s} split). Thresholds and deferral fixed on validation.",
                          f"tab:fusion_{h}_{s}", od / f"fusion_{h}.tex")
            fig, ax = plt.subplots(figsize=(3.6, 3.0))
            ax.plot(cov, risk, label="ordered by agent uncertainty", color=R.PALETTE[0])
            ax.plot(cov2, risk2, label="random order", color="grey", ls=":")
            ax.axvline(fcfg["deferral_coverage"], color=R.PALETTE[1], lw=0.8, ls="--")
            ax.set(xlabel="Coverage (fraction not deferred)", ylabel="Brier score of retained cases",
                   title=f"Risk-coverage {h} ({s})")
            ax.legend(frameon=False, fontsize=7)
            fig.savefig(od / "figures" / f"risk_coverage_{h}.pdf", bbox_inches="tight")
            fig.savefig(od / "figures" / f"risk_coverage_{h}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
            for _, r in df.iterrows():
                log.info("%s %s %-28s AUROC %.3f AUPRC %.3f (Δ vs TMT %+.3f)", s, h, r.model, r.auroc, r.auprc,
                         r.delta_auprc_vs_tmt)
            log.info("%s %s deferral: coverage %.3f, ACS prevalence retained %.3f vs deferred %.3f, AURC %.4f vs random %.4f",
                     s, h, sel_row["coverage"], sel_row["acs_prevalence_retained"], sel_row["acs_prevalence_deferred"],
                     aurc, aurc_rand)
    if args.final:
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(f"agent-layer final evaluation at {datetime.now().isoformat()}\n")


if __name__ == "__main__":
    main()
