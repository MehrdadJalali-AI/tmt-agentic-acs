#!/usr/bin/env python
"""Step 50 (GPU server): robustness of the frozen TMT (proposal Phase 6, docs/03 E7). No retraining.

The trained checkpoints are re-run on perturbed inputs of the evaluation splits:
  modality   : remove ECG / clinical / events (labs + vitals) and each pair, at test time
               (full TMT, 5 seeds, vs. TMT trained without modality dropout, 3 seeds, at T3)
  temporal   : remove prior ECGs; remove historical laboratory values; both; keep only the k most recent events
               (k = 8, 16, 32); remove troponin tokens
  noise      : additive noise on the CURRENT-visit ECGs (index + repeat; archived prior ECGs untouched):
               baseline wander (0.05-0.5 Hz), EMG-like broadband noise, 60 Hz powerline,
               at SNR 24 / 18 / 12 / 6 dB relative to the power of each lead
Calibration: Platt parameters of each seed are fitted on the UNPERTURBED calibration split (deployment setting).
Statistics: patient-level bootstrap, AUPRC difference to the clean input with paired CI.

  python scripts/50_robustness.py                         # T3, all conditions, splits val/test/test_temporal
  python scripts/50_robustness.py --horizons T0 T1 --families modality
Outputs: results/<run_tag>/robustness/robustness_<split>.csv/.tex, figures, timing.json (inference speed)
These analyses use the test sets after the one-time evaluation of the TMT; report them as robustness analyses of
the frozen model (pre-specified in the proposal, not used for any model choice).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk import report as R  # noqa: E402
from acsrisk.common import Paths, base_parser, config_from_args, setup_logging, write_json  # noqa: E402
from acsrisk.data import batch, build_horizon_data  # noqa: E402
from acsrisk.mimic import MM_COLS  # noqa: E402
from acsrisk.model import TemporalMultimodalTransformer  # noqa: E402

FS = 250.0
SNRS = (24, 18, 12, 6)
MODALITY = ["drop_ecg", "drop_clin", "drop_events", "only_events", "only_clin", "only_ecg"]
TEMPORAL = ["no_prior_ecg", "no_hist_labs", "no_prior_any", "events_last_32", "events_last_16", "events_last_8",
            "no_troponin_tokens"]
NOISE = [f"noise_{k}_{s}" for k in ("bw", "emg", "pli") for s in SNRS]
PRETTY = {"clean": "Clean input", "drop_ecg": "Without ECG", "drop_clin": "Without clinical",
          "drop_events": "Without labs + vitals", "only_events": "Labs + vitals only", "only_clin": "Clinical only",
          "only_ecg": "ECG only", "no_prior_ecg": "Without prior ECGs", "no_hist_labs": "Without historical labs",
          "no_prior_any": "Without prior ECGs and historical labs", "events_last_32": "Last 32 events only",
          "events_last_16": "Last 16 events only", "events_last_8": "Last 8 events only",
          "no_troponin_tokens": "Without troponin results"}
NOISE_NAME = {"bw": "baseline wander", "emg": "EMG-like noise", "pli": "60 Hz powerline"}


def family(cond: str) -> str:
    if cond == "clean":
        return "clean"
    if cond in MODALITY:
        return "modality"
    if cond in TEMPORAL:
        return "temporal"
    return "noise"


def pretty(cond: str) -> str:
    if cond.startswith("noise_"):
        _, k, s = cond.split("_")
        return f"ECG {NOISE_NAME[k]}, SNR {s} dB"
    return PRETTY[cond]


def add_noise(ecg: torch.Tensor, mask: torch.Tensor, kind: str, snr_db: float, gen: torch.Generator) -> torch.Tensor:
    """ecg: (B, E, 12, T) z-scored leads; mask: (B, E) recordings to perturb."""
    B, E, L, T = ecg.shape
    dev = ecg.device
    t = torch.arange(T, device=dev, dtype=torch.float32) / FS
    if kind == "bw":
        f = 0.05 + 0.45 * torch.rand(B, E, L, 3, 1, generator=gen, device=dev)
        ph = 2 * np.pi * torch.rand(B, E, L, 3, 1, generator=gen, device=dev)
        n = torch.sin(2 * np.pi * f * t + ph).sum(3)
    elif kind == "emg":
        n = torch.randn(B, E, L, T, generator=gen, device=dev)
    elif kind == "pli":
        ph = 2 * np.pi * torch.rand(B, E, 1, 1, generator=gen, device=dev)
        n = torch.sin(2 * np.pi * 60.0 * t + ph).expand(B, E, L, T)
    else:
        raise ValueError(kind)
    n = n / n.pow(2).mean(-1, keepdim=True).clamp_min(1e-8).sqrt()            # unit power
    ps = ecg.pow(2).mean(-1, keepdim=True).clamp_min(1e-8)
    n = n * (ps * 10 ** (-snr_db / 10)).sqrt()
    return ecg + n * mask[:, :, None, None].float()


def perturb(b: dict, cond: str, trop_id: int, gen: torch.Generator) -> dict:
    b = dict(b)
    if cond in ("drop_ecg", "only_events", "only_clin"):
        b["ecg_present"] = torch.zeros_like(b["ecg_present"])
    if cond in ("drop_clin", "only_events", "only_ecg"):
        b["clin_miss"] = torch.ones_like(b["clin_miss"])
    if cond in ("drop_events", "only_clin", "only_ecg"):
        b["ev_mask"] = torch.zeros_like(b["ev_mask"])
    if cond in ("no_prior_ecg", "no_prior_any"):
        b["ecg_present"] = b["ecg_present"] & (b["ecg_role"] != 3)
    if cond in ("no_hist_labs", "no_prior_any"):
        b["ev_mask"] = b["ev_mask"] & (b["ev_val"][..., 3] < 0.5)
    if cond.startswith("events_last_"):
        k = int(cond.rsplit("_", 1)[1])
        m = b["ev_mask"].clone()
        m[:, k:] = False                                   # events are stored most recent first
        b["ev_mask"] = m
    if cond == "no_troponin_tokens" and trop_id > 0:
        b["ev_mask"] = b["ev_mask"] & (b["ev_item"] != trop_id)
    if cond.startswith("noise_"):
        _, kind, snr = cond.split("_")
        cur = b["ecg_present"] & ((b["ecg_role"] == 1) | (b["ecg_role"] == 2))
        b["ecg"] = add_noise(b["ecg"], cur, kind, float(snr), gen)
    return b


@torch.no_grad()
def logits(model, data, rows, device, bs, amp, cond, trop_id, seed):
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    out = []
    for i in range(0, len(rows), bs):
        b = perturb(batch(data, rows[i:i + bs], device), cond, trop_id, gen)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out.append(model(b)["logit"].float().cpu())
    return torch.cat(out).numpy()


def platt_params(pred_file: Path):
    p = pd.read_parquet(pred_file)
    cal = (p["split"] == "calib").to_numpy()
    x = M.logit(p["p_joint"].to_numpy())
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[cal].reshape(-1, 1), p.loc[cal, "y"])
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--horizons", nargs="+", default=["T3"])
    ap.add_argument("--families", nargs="+", default=["modality", "temporal", "noise"])
    ap.add_argument("--splits", nargs="+", default=["val", "test", "test_temporal"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("50_robustness", cfg, paths)
    out = paths.results / "robustness"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    dev_cfg = cfg["compute"]["device"]
    device = torch.device("cuda" if (dev_cfg in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    amp = cfg["train"]["amp"] == "bf16" and device.type == "cuda"
    bs = cfg["train"]["batch_size"] * 2
    conds = ["clean"] + [c for c in MODALITY + TEMPORAL + NOISE if family(c) in args.families]
    timing, all_rows = {}, []

    for h in args.horizons:
        data = build_horizon_data(cfg, paths, h)
        if cfg["train"]["ecg_on_gpu"] and device.type == "cuda":
            data.ecg_bank = data.ecg_bank.to(device)
        trop_id = data.item_names.index("troponin_t") + 1 if "troponin_t" in data.item_names else 0
        rows = np.where(np.isin(data.split, args.splits))[0]
        y, split, subj = data.y.numpy()[rows], data.split[rows], data.subject_id[rows]
        groups = {"main": [s for s in cfg["project"]["seeds"]]}
        if h == cfg["train"]["ablation_horizon"]:
            groups["no_moddrop"] = list(cfg["train"]["ablation_seeds"])
        for variant, seeds in groups.items():
            v_conds = conds if variant == "main" else [c for c in conds if family(c) in ("clean", "modality")]
            if len(v_conds) <= 1:
                continue
            P = {c: [] for c in v_conds}
            for s in seeds:
                run = f"{variant}_{h}_s{s}"
                ck = paths.checkpoints / run / "best.pt"
                pf = paths.results / "runs" / run / "predictions.parquet"
                if not ck.exists() or not pf.exists():
                    log.warning("%s missing -> skipped", run)
                    continue
                model = TemporalMultimodalTransformer(cfg, len(data.clin_names), len(data.item_names), len(MM_COLS),
                                                      variant).to(device)
                model.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model"])
                a, b0 = platt_params(pf)
                for ci_, c in enumerate(v_conds):
                    t0 = time.time()
                    lg = logits(model, data, rows, device, bs, amp, c, trop_id, seed=1000 * s + ci_)
                    if c == "clean" and variant == "main" and f"{h}" not in timing:
                        el = time.time() - t0
                        t1 = time.time()
                        sub = rows[:200]
                        for r in sub:
                            logits(model, data, np.array([r]), device, 1, amp, "clean", trop_id, 0)
                        timing[h] = {"stays": int(len(rows)), "batch_size": bs, "seconds_batched": el,
                                     "ms_per_stay_batched": 1000 * el / len(rows),
                                     "ms_per_stay_single": 1000 * (time.time() - t1) / len(sub),
                                     "device": str(device), "parameters_M": sum(p.numel() for p in model.parameters()) / 1e6}
                    P[c].append(1 / (1 + np.exp(-(a * lg + b0))))
                log.info("%s: %d conditions done", run, len(v_conds))
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            P = {c: np.mean(v, axis=0) for c, v in P.items() if v}
            if "clean" not in P:
                continue
            for sp in args.splits:
                m = split == sp
                if m.sum() == 0:
                    continue
                Ps = {c: p[m] for c, p in P.items()}
                boot = M.cluster_bootstrap(y[m], Ps, subj[m], args.n_boot, 7,
                                           lambda a_, b_: M.average_precision_score(a_, b_))
                base = M.average_precision_score(y[m], Ps["clean"])
                for c, p in Ps.items():
                    ap_ = M.average_precision_score(y[m], p)
                    lo, hi = M.ci(boot[c])
                    dlo, dhi = M.ci(boot[c] - boot["clean"]) if c != "clean" else (np.nan, np.nan)
                    all_rows.append({"horizon": h, "split": sp, "model": "TMT" if variant == "main" else
                                     "TMT without modality dropout", "family": family(c), "condition": c,
                                     "label": pretty(c), "n": int(m.sum()), "acs": int(y[m].sum()),
                                     "auroc": M.roc_auc_score(y[m], p), "auprc": ap_, "auprc_lo": lo, "auprc_hi": hi,
                                     "delta_auprc": ap_ - base, "delta_lo": dlo, "delta_hi": dhi,
                                     "relative_change_pct": 100 * (ap_ - base) / base,
                                     "brier": float(np.mean((p - y[m]) ** 2))})
        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    prev = out / "robustness_all.csv"                 # keep results of earlier calls for other horizons/families
    if prev.exists() and not df.empty:
        old = pd.read_csv(prev)
        key = set(zip(df.horizon, df.model, df.condition))
        old = old[[k not in key for k in zip(old.horizon, old.model, old.condition)]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(prev, index=False)
    tj = out / "timing.json"
    if tj.exists():
        import json
        timing = {**json.loads(tj.read_text()), **timing}
    write_json(tj, timing)
    for sp in sorted(df.split.unique()):
        d = df[df.split == sp].sort_values(["horizon", "model"], kind="stable")
        if d.empty:
            continue
        d.to_csv(out / f"robustness_{sp}.csv", index=False)
        show = d.assign(**{"AUPRC (95% CI)": [f"{a:.3f} ({l:.3f}--{u:.3f})" for a, l, u in zip(d.auprc, d.auprc_lo, d.auprc_hi)],
                           "Delta AUPRC (95% CI)": ["--" if c == "clean" else f"{a:+.3f} ({l:+.3f}, {u:+.3f})"
                                                    for c, a, l, u in zip(d.condition, d.delta_auprc, d.delta_lo, d.delta_hi)],
                           "AUROC": d.auroc.map(lambda v: f"{v:.3f}")})
        R.latex_table(show[["horizon", "model", "label", "AUROC", "AUPRC (95% CI)", "Delta AUPRC (95% CI)"]],
                      f"Robustness of the frozen TMT ({sp}).", f"tab:robustness_{sp}", out / f"robustness_{sp}.tex")
        # figures: noise curves, modality bars
        for h in d.horizon.unique():
            dh = d[(d.horizon == h) & (d.model == "TMT")]
            nz = dh[dh.family == "noise"]
            if not nz.empty:
                fig, ax = plt.subplots(figsize=(4.2, 3.2))
                clean = dh[dh.condition == "clean"].auprc.iloc[0]
                for k, col in zip(("bw", "emg", "pli"), ("#1f77b4", "#d62728", "#2ca02c")):
                    s = nz[nz.condition.str.startswith(f"noise_{k}_")].copy()
                    s["snr"] = s.condition.str.rsplit("_", n=1).str[1].astype(int)
                    s = s.sort_values("snr", ascending=False)
                    ax.errorbar(s.snr, s.auprc, yerr=[s.auprc - s.auprc_lo, s.auprc_hi - s.auprc], marker="o",
                                color=col, label=NOISE_NAME[k], capsize=2)
                ax.axhline(clean, color="k", ls="--", lw=1, label="clean")
                ax.invert_xaxis()
                ax.set_xlabel("SNR of added noise (dB)")
                ax.set_ylabel("AUPRC")
                ax.set_title(f"ECG noise ({h}, {sp})", fontsize=9)
                ax.legend(fontsize=7)
                fig.tight_layout()
                for ext in ("pdf", "png"):
                    fig.savefig(out / "figures" / f"noise_{h}_{sp}.{ext}", dpi=200)
                plt.close(fig)
            md = d[(d.horizon == h) & d.family.isin(["clean", "modality"])]
            if md.model.nunique() >= 1 and not md.empty:
                fig, ax = plt.subplots(figsize=(5.2, 3.2))
                labs = ["clean"] + MODALITY
                x = np.arange(len(labs))
                for j, (mname, col) in enumerate((("TMT", "#1f77b4"), ("TMT without modality dropout", "#ff7f0e"))):
                    s = md[md.model == mname].set_index("condition").reindex(labs)
                    if s.auprc.notna().any():
                        ax.bar(x + (j - 0.5) * 0.38, s.auprc, 0.38, yerr=[s.auprc - s.auprc_lo, s.auprc_hi - s.auprc],
                               color=col, label=mname, capsize=2)
                ax.set_xticks(x)
                ax.set_xticklabels([pretty(c) for c in labs], rotation=35, ha="right", fontsize=7)
                ax.set_ylabel("AUPRC")
                ax.set_title(f"Missing modalities at test time ({h}, {sp})", fontsize=9)
                ax.legend(fontsize=7)
                fig.tight_layout()
                for ext in ("pdf", "png"):
                    fig.savefig(out / "figures" / f"modality_{h}_{sp}.{ext}", dpi=200)
                plt.close(fig)
    log.info("robustness summary (test):\n%s", df[df.split == "test"][["horizon", "model", "condition", "auprc",
                                                                       "delta_auprc", "delta_lo", "delta_hi"]].to_string(index=False))
    log.info("timing: %s", timing)


if __name__ == "__main__":
    main()
