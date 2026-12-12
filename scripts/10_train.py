#!/usr/bin/env python
"""Step 10 (GPU server): train the Temporal Multimodal Transformer for one (variant, horizon, seed).

  python scripts/10_train.py --horizon T3 --seed 11 --variant main [--resume]

* checkpoints every epoch to checkpoints/<run_tag>/<variant>_<horizon>_s<seed>/last.pt (+ best.pt)
* --resume continues from last.pt (model, optimiser, scheduler, epoch, early-stopping state)
* early stopping on validation AUPRC; selection uses ONLY train/val
* at the end the best checkpoint predicts every split and exports embeddings:
    results/<run_tag>/runs/<run>/predictions.parquet  (stay_id, subject_id, split, y, p_joint, p_ecg, p_clin, p_lab)
    results/<run_tag>/runs/<run>/embeddings.npz        (z_ecg, z_clin, z_lab, z_joint per stay — for the agents)
    results/<run_tag>/runs/<run>/history.csv, meta.json
Variants (ablations, docs/03 E3): main, no_time, no_cross, no_prior, no_moddrop,
ecg_only, clin_only, lab_only, ecg_clin, ecg_lab, clin_lab
"""

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from acsrisk.common import Paths, base_parser, config_from_args, set_seed, setup_logging, write_json  # noqa: E402
from acsrisk.data import batch, build_horizon_data  # noqa: E402
from acsrisk.mimic import MM_COLS  # noqa: E402
from acsrisk.model import MODALITIES, TemporalMultimodalTransformer, loss_fn  # noqa: E402

VARIANTS = ["main", "no_time", "no_cross", "no_prior", "no_moddrop", "ecg_only", "clin_only", "lab_only",
            "ecg_clin", "ecg_lab", "clin_lab"]


def augment(ecg: torch.Tensor, a: dict) -> torch.Tensor:
    B, E, L, T = ecg.shape
    scale = 1 + a["amp_scale"] * (2 * torch.rand(B, E, L, 1, device=ecg.device) - 1)
    ecg = ecg * scale + a["noise_sd"] * torch.randn_like(ecg)
    keep = (torch.rand(B, E, L, 1, device=ecg.device) > a["lead_dropout"]).float()
    ecg = ecg * keep
    if a["max_shift"]:
        s = int(torch.randint(-a["max_shift"], a["max_shift"] + 1, (1,)))
        ecg = torch.roll(ecg, s, dims=-1)
    return ecg


@torch.no_grad()
def predict(model, data, rows, device, bs, amp):
    model.eval()
    outs = {"logit": [], **{m: [] for m in MODALITIES}, **{f"z_{m}": [] for m in (*MODALITIES, "joint")}}
    for i in range(0, len(rows), bs):
        b = batch(data, rows[i:i + bs], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            o = model(b)
        outs["logit"].append(o["logit"].float().cpu())
        for m in MODALITIES:
            outs[m].append(o["aux"][m].float().cpu())
            outs[f"z_{m}"].append(o["z"][m].float().cpu().half())
        outs["z_joint"].append(o["z_joint"].float().cpu().half())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--horizon", default="T3")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--variant", default="main", choices=VARIANTS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true", help="retrain even if the run is already finished")
    args = ap.parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    run = f"{args.variant}_{args.horizon}_s{args.seed}"
    log = setup_logging(f"10_train_{run}", cfg, paths)
    ckdir = paths.checkpoints / run
    outdir = paths.results / "runs" / run
    ckdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "predictions.parquet").exists() and not args.force:
        log.info("run %s already finished -> skipping (use --force to retrain)", run)
        return

    set_seed(args.seed)
    t = cfg["train"]
    dev_cfg = cfg["compute"]["device"]
    device = torch.device("cuda" if (dev_cfg in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    amp = t["amp"] == "bf16" and device.type == "cuda"
    log.info("device=%s amp=%s gpu=%s", device, amp, torch.cuda.get_device_name(0) if device.type == "cuda" else "-")

    data = build_horizon_data(cfg, paths, args.horizon, variant_drop_prior=args.variant == "no_prior")
    if t["ecg_on_gpu"] and device.type == "cuda":
        data.ecg_bank = data.ecg_bank.to(device)
    tr, va = data.subset("train"), data.subset("val")
    y = data.y.numpy()
    log.info("stays train=%d (pos %d) val=%d (pos %d); ECG bank=%s (%.1f GB); clin features=%d; event items=%d",
             len(tr), int(y[tr].sum()), len(va), int(y[va].sum()), tuple(data.ecg_bank.shape),
             data.ecg_bank.numel() * 2 / 1e9, len(data.clin_names), len(data.item_names))

    model = TemporalMultimodalTransformer(cfg, len(data.clin_names), len(data.item_names), len(MM_COLS),
                                          args.variant).to(device)
    log.info("parameters=%.2fM variant=%s active modalities=%s", sum(p.numel() for p in model.parameters()) / 1e6,
             args.variant, model.active)
    pos_w = torch.tensor((len(tr) - y[tr].sum()) / max(y[tr].sum(), 1), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps_per_epoch = math.ceil(len(tr) / t["batch_size"])
    total = steps_per_epoch * t["max_epochs"]
    warm = max(1, int(t["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    start_epoch, best, bad_epochs, history = 0, -1.0, 0, []
    last = ckdir / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best, bad_epochs, history = ck["epoch"] + 1, ck["best"], ck["bad_epochs"], ck["history"]
        log.info("RESUMED from %s at epoch %d (best val AUPRC %.4f)", last, start_epoch, best)
    elif last.exists():
        log.warning("checkpoint exists but --resume not given: starting from scratch (old checkpoint overwritten)")

    for epoch in range(start_epoch, t["max_epochs"]):
        if bad_epochs >= t["patience"]:
            break
        model.train()
        t0, losses = time.time(), []
        perm = tr[np.random.default_rng(args.seed * 1000 + epoch).permutation(len(tr))]
        for i in range(0, len(perm), t["batch_size"]):
            b = batch(data, perm[i:i + t["batch_size"]], device)
            b["ecg"] = augment(b["ecg"], t["augment"])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(b, train_moddrop=True)
                loss = loss_fn(out, b["y"], cfg, pos_w, model.active)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step(); sched.step()
            losses.append(loss.item())
        pv = predict(model, data, va, device, t["batch_size"] * 2, amp)
        p = 1 / (1 + np.exp(-pv["logit"]))
        yv = y[va]
        auprc = float(average_precision_score(yv, p)) if 0 < yv.sum() < len(yv) else float("nan")
        auroc = float(roc_auc_score(yv, p)) if 0 < yv.sum() < len(yv) else float("nan")
        improved = np.isfinite(auprc) and auprc > best
        if improved:
            best, bad_epochs = auprc, 0
        else:
            bad_epochs += 1
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auprc": auprc, "val_auroc": auroc,
                        "lr": sched.get_last_lr()[0], "seconds": time.time() - t0})
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                 "best": best, "bad_epochs": bad_epochs, "history": history, "variant": args.variant,
                 "horizon": args.horizon, "seed": args.seed, "clin_names": data.clin_names,
                 "item_names": data.item_names}
        torch.save(state, ckdir / "last.pt.tmp"); (ckdir / "last.pt.tmp").replace(last)
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auprc": best}, ckdir / "best.pt")
        log.info("epoch %3d loss %.4f val AUPRC %.4f AUROC %.4f %s (%.0fs)", epoch, history[-1]["train_loss"],
                 auprc, auroc, "*" if improved else "", history[-1]["seconds"])

    pd.DataFrame(history).to_csv(outdir / "history.csv", index=False)
    best_ck = torch.load(ckdir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model"])
    rows = np.arange(len(data.stay_id))
    pr = predict(model, data, rows, device, t["batch_size"] * 2, amp)
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    pred = pd.DataFrame({"stay_id": data.stay_id, "subject_id": data.subject_id, "split": data.split, "y": y,
                         "logit": pr["logit"], "p_joint": sig(pr["logit"]),
                         **{f"p_{m}": sig(pr[m]) for m in MODALITIES}})
    pred.to_parquet(outdir / "predictions.parquet", index=False)
    np.savez_compressed(outdir / "embeddings.npz", stay_id=data.stay_id,
                        **{k: v for k, v in pr.items() if k.startswith("z_")})
    write_json(outdir / "meta.json", {"run": run, "variant": args.variant, "horizon": args.horizon, "seed": args.seed,
                                      "best_epoch": best_ck["epoch"], "best_val_auprc": best,
                                      "epochs_run": len(history), "device": str(device)})
    (ckdir / "DONE").write_text("finished\n")
    log.info("finished %s: best val AUPRC %.4f at epoch %d", run, best, best_ck["epoch"])
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
