#!/usr/bin/env python
"""Step 33 (GPU recommended; CPU works, slower): train the three specialised agents (E4/E5).

Agent m in {ecg, clin, lab}, horizon T:
  input  = frozen modality-specific embedding z_m from the single-modality TMT run (3 seeds)
           + deterministic tool features of that modality (tools_<T>.parquet), train-only standardisation
  head   = deep ensemble (default) | single MLP | MC-dropout | logistic regression | gradient boosting
  output = probability p_m (Platt-calibrated on `calib`), uncertainty u_m (member disagreement), availability
E4 (head x input comparison) runs at agents.e4_horizon; the default agent runs at every horizon.
Outputs: results/<run_tag>/agents/agent_outputs_<T>.parquet, e4_heads_val.csv, e5_uncertainty_val.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk.agents import MODS, agent_config, agent_dir, agent_parser, agent_proc  # noqa: E402
from acsrisk.agents.fusion import risk_coverage  # noqa: E402
from acsrisk.agents.heads import Head, standardise  # noqa: E402
from acsrisk.common import Paths, Timer, set_seed, setup_logging  # noqa: E402


def load_z(paths: Paths, variant: str, h: str, seed: int, mod: str, stay_ids: np.ndarray):
    f = paths.results / "runs" / f"{variant}_{h}_s{seed}" / "embeddings.npz"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing — run scripts/30_train_single_modality.sh first")
    z = np.load(f)
    order = pd.Series(np.arange(len(z["stay_id"])), index=z["stay_id"]).reindex(stay_ids).to_numpy()
    return z[f"z_{mod}"].astype(np.float32)[order]


def availability(c: pd.DataFrame, tools: pd.DataFrame, events: pd.DataFrame, h: str) -> dict:
    cur_lab = set(events.loc[(events["source"] == "lab") & (events["is_hist"] == 0), "stay_id"])
    return {"ecg": (c["t_ecg_index"] <= c[h]).to_numpy(), "clin": np.ones(len(c), bool),
            "lab": c["stay_id"].isin(cur_lab).to_numpy()}


def main():
    ap = agent_parser(__doc__)
    ap.add_argument("--skip-e4", action="store_true")
    args = ap.parse_args()
    cfg = agent_config(args)
    a = cfg["agents"]
    paths = Paths(cfg).ensure()
    log = setup_logging("33_train_agents", cfg, paths)
    out = agent_dir(cfg, paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device=%s", device)
    c = pd.read_parquet(paths.processed / "cohort_final.parquet").sort_values("stay_id").reset_index(drop=True)
    if a["limit_stays"]:
        c = pd.concat([g.head(int(a["limit_stays"]) // 6) for _, g in c.groupby("split")]).sort_values("stay_id").reset_index(drop=True)
    y = c["label_acs"].to_numpy()
    split = c["split"].to_numpy()
    e4_rows, e5_rows = [], []
    e4_h = a.get("e4_horizon", "T3")

    for h in a["horizons"]:
        tools = pd.read_parquet(agent_proc(cfg, paths) / f"tools_{h}.parquet").set_index("stay_id").reindex(c["stay_id"])
        events = pd.read_parquet(paths.processed / f"events_{h}.parquet", columns=["stay_id", "source", "is_hist"])
        av = availability(c, tools, events, h)
        res = c[["stay_id", "subject_id", "split"]].assign(y=y)
        for mod in MODS:
            tcols = [col for col in tools.columns if col.startswith(f"{mod}__")]
            T_all = tools[tcols].to_numpy(dtype=np.float32)
            Z = {s: load_z(paths, a["source_variant"][mod], h, s, mod, c["stay_id"].to_numpy()) for s in a["source_seeds"]}
            fit = (split == a["fit_split"]) & av[mod]
            es = (split == a["early_stop_split"]) & av[mod]
            n_pos = int(y[fit].sum())
            if fit.sum() < 50 or n_pos < 5 or es.sum() < 20 or 0 in (y[es].sum(), (1 - y[es]).sum()):
                log.warning("%s %s agent: too few available stays (fit=%d, ACS=%d, early-stop=%d) -> agent marked "
                            "unavailable at this horizon", h, mod, fit.sum(), n_pos, es.sum())
                res[f"p_{mod}"], res[f"u_{mod}"], res[f"avail_{mod}"] = np.nan, np.nan, 0
                continue
            configs = [(hd, inp) for hd in a["heads"] for inp in a["inputs"]] if (h == e4_h and not args.skip_e4) \
                else [(a["default_head"], a["default_inputs"])]
            for head_name, inputs in configs:
                members = []
                with Timer(log, f"{h} {mod} {head_name} {inputs}"):
                    for s in a["source_seeds"]:
                        set_seed(s)
                        parts = {"z_tools": [Z[s], T_all], "z_only": [Z[s]], "tools_only": [T_all]}[inputs]
                        X = np.concatenate(parts, axis=1)
                        Xf, Xe, Xa = standardise(X[fit], X[es], X)
                        head = Head(head_name, a["deep_ensemble"], s, device, a["mc_dropout_passes"])
                        head.fit(Xf, y[fit], Xe, y[es])
                        members.append(head.member_probs(Xa))
                        if inputs == "tools_only":
                            break                                   # tools do not depend on the embedding seed
                P = np.concatenate(members, axis=0)
                p_raw, u = P.mean(0), (P.std(0) if P.shape[0] > 1 else np.full(P.shape[1], np.nan))
                cal = (split == a["calib_split"]) & av[mod]
                if cal.sum() < 20 or 0 in (y[cal].sum(), (1 - y[cal]).sum()):
                    log.warning("%s %s: calibration subset too small (%d) -> using calib+select", h, mod, cal.sum())
                    cal = np.isin(split, [a["calib_split"], a["early_stop_split"]]) & av[mod]
                lr = LogisticRegression(C=1e6, max_iter=1000).fit(M.logit(p_raw[cal])[:, None], y[cal])
                p = lr.predict_proba(M.logit(p_raw)[:, None])[:, 1]
                vm = (split == "val") & av[mod]
                if vm.sum() and 0 < y[vm].sum() < vm.sum():
                    e4_rows.append({"horizon": h, "agent": mod, "head": head_name, "inputs": inputs,
                                    "n_val": int(vm.sum()), "auroc": M.roc_auc_score(y[vm], p[vm]),
                                    "auprc": M.average_precision_score(y[vm], p[vm]),
                                    "brier": float(np.mean((p[vm] - y[vm]) ** 2))})
                    if np.isfinite(u[vm]).all():
                        _, _, aurc = risk_coverage(y[vm], p[vm], u[vm])
                        err = np.abs((p[vm] >= 0.5) - y[vm])
                        e5_rows.append({"horizon": h, "agent": mod, "head": head_name, "inputs": inputs,
                                        "aurc_brier": aurc,
                                        "auroc_u_for_errors": M.roc_auc_score(err, u[vm]) if 0 < err.sum() < len(err) else np.nan})
                if head_name == a["default_head"] and inputs == a["default_inputs"]:
                    res[f"p_{mod}"] = np.where(av[mod], p, np.nan)
                    res[f"u_{mod}"] = np.where(av[mod], u, np.nan)
                    res[f"avail_{mod}"] = av[mod].astype(int)
        res.to_parquet(out / f"agent_outputs_{h}.parquet", index=False)
        log.info("%s: agent outputs saved; availability ecg=%.3f clin=%.3f lab=%.3f", h,
                 res.avail_ecg.mean(), res.avail_clin.mean(), res.avail_lab.mean())
    if e4_rows:
        pd.DataFrame(e4_rows).to_csv(out / "e4_heads_val.csv", index=False)
    if e5_rows:
        pd.DataFrame(e5_rows).to_csv(out / "e5_uncertainty_val.csv", index=False)
    log.info("E4/E5 tables written to %s", out)


if __name__ == "__main__":
    main()
