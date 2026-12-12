"""Turns processed parquet/HDF5 files into in-memory tensors for one horizon.

All normalisation statistics are fitted on the TRAIN split only.
Training batches are assembled by indexing pre-built tensors (no DataLoader, no small-file IO).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from acsrisk.common import Paths, read_json
from acsrisk.ecg import load_ecgs
from acsrisk.mimic import MM_COLS

ROLE_IDS = {"pad": 0, "index": 1, "current": 2, "prior": 3}


@dataclass
class HorizonData:
    stay_id: np.ndarray
    subject_id: np.ndarray
    split: np.ndarray
    y: torch.Tensor            # (n,)
    ecg_bank: torch.Tensor     # (n_ecg, 12, T) float16
    ecg_idx: torch.Tensor      # (n, E) long, -1 = pad
    ecg_dt: torch.Tensor       # (n, E) hours before T
    ecg_role: torch.Tensor     # (n, E) long
    ecg_meas: torch.Tensor     # (n, E, M) normalised machine measurements (0 if missing)
    ecg_meas_mask: torch.Tensor
    clin_x: torch.Tensor       # (n, F)
    clin_miss: torch.Tensor    # (n, F) bool
    ev_item: torch.Tensor      # (n, K) long, 0 = pad
    ev_val: torch.Tensor       # (n, K, 4) [value_norm, above_uln, uln_known, is_hist]
    ev_dt: torch.Tensor        # (n, K)
    ev_mask: torch.Tensor      # (n, K) bool, True = real token
    clin_names: list
    item_names: list

    def subset(self, split: str) -> np.ndarray:
        return np.where(self.split == split)[0]


def _robust(train_vals: np.ndarray) -> tuple[float, float]:
    v = train_vals[np.isfinite(train_vals)]
    if len(v) == 0:
        return 0.0, 1.0
    med = float(np.median(v))
    iqr = float(np.subtract(*np.percentile(v, [75, 25])))
    return med, iqr if iqr > 1e-8 else (float(v.std()) or 1.0)


def _slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def build_horizon_data(cfg: dict, paths: Paths, horizon: str, variant_drop_prior: bool = False) -> HorizonData:
    proc = paths.processed
    cohort = pd.read_parquet(proc / "cohort_final.parquet")
    cohort = cohort.sort_values("stay_id").reset_index(drop=True)
    n = len(cohort)
    train_mask = (cohort["split"] == "train").to_numpy()
    T = cohort[horizon]

    # ---------------- ECG links for this horizon
    links = pd.read_parquet(proc / "ecg_links.parquet")
    eidx = pd.read_parquet(proc / "ecg_index.parquet")
    ok = eidx[eidx["qc"] == "ok"]
    links = links[links["study_id"].isin(ok["study_id"])].merge(cohort[["stay_id", horizon]], on="stay_id")
    links = links[links["ecg_time"] <= links[horizon]]
    if variant_drop_prior:
        links = links[links["role"] != "prior"]
    links["dt"] = (links[horizon] - links["ecg_time"]).dt.total_seconds() / 3600.0
    E, max_prior = cfg["ecg"]["max_ecgs"], cfg["ecg"]["max_prior"]
    links["prio"] = links["role"].map({"index": 0, "current": 1, "prior": 2})
    links = links.sort_values(["stay_id", "prio", "dt"])
    pri = links[links["role"] == "prior"].groupby("stay_id").head(max_prior)
    links = pd.concat([links[links["role"] != "prior"], pri]).sort_values(["stay_id", "prio", "dt"])
    links = links.groupby("stay_id").head(E)
    links["slot"] = links.groupby("stay_id").cumcount()

    bank_ids = np.sort(links["study_id"].unique())
    bank = load_ecgs(paths.ecg_shards, eidx, bank_ids)
    bank_pos = pd.Series(np.arange(len(bank_ids)), index=bank_ids)
    row_of = pd.Series(np.arange(n), index=cohort["stay_id"].to_numpy())
    r = row_of.loc[links["stay_id"]].to_numpy()
    s = links["slot"].to_numpy()
    ecg_idx = np.full((n, E), -1, dtype=np.int64)
    ecg_dt = np.zeros((n, E), dtype=np.float32)
    ecg_role = np.zeros((n, E), dtype=np.int64)
    ecg_idx[r, s] = bank_pos.loc[links["study_id"]].to_numpy()
    ecg_dt[r, s] = links["dt"].to_numpy()
    ecg_role[r, s] = links["role"].map(ROLE_IDS).to_numpy()

    mm = eidx.set_index("study_id")[MM_COLS]
    meas = np.zeros((n, E, len(MM_COLS)), dtype=np.float32)
    meas[r, s] = mm.loc[links["study_id"]].to_numpy(dtype=np.float32)
    meas_mask = np.isfinite(meas) & (ecg_idx[..., None] >= 0)
    for k in range(len(MM_COLS)):
        med, iqr = _robust(meas[train_mask][..., k][meas_mask[train_mask][..., k]])
        meas[..., k] = (meas[..., k] - med) / iqr
    meas = np.where(meas_mask, np.clip(meas, -10, 10), 0.0).astype(np.float32)

    # ---------------- clinical static (normalise on train)
    clin = pd.read_parquet(proc / f"static_{horizon}.parquet").set_index("stay_id").loc[cohort["stay_id"]]
    clin_names = list(clin.columns)
    X = clin.to_numpy(dtype=np.float32, copy=True)
    miss = ~np.isfinite(X)
    for k in range(X.shape[1]):
        med, iqr = _robust(X[train_mask, k])
        X[:, k] = (X[:, k] - med) / iqr
    X = np.where(miss, 0.0, np.clip(X, -10, 10)).astype(np.float32)

    # ---------------- events (labs + vitals)
    ev = pd.read_parquet(proc / f"events_{horizon}.parquet")
    ev = ev[ev["stay_id"].isin(cohort["stay_id"])]
    item_names = sorted(ev["item"].unique().tolist())
    item_id = {name: i + 1 for i, name in enumerate(item_names)}
    vals = ev["value"].to_numpy(dtype=float)
    if cfg["labs"]["log_transform"]:
        vals = np.where(ev["source"].to_numpy() == "lab", _slog(vals), vals)
    ev = ev.assign(v=vals)
    train_stays = set(cohort.loc[train_mask, "stay_id"])
    is_train = ev["stay_id"].isin(train_stays).to_numpy()
    norm = np.zeros(len(ev), dtype=np.float32)
    for name in item_names:
        m = (ev["item"] == name).to_numpy()
        med, iqr = _robust(ev["v"].to_numpy()[m & is_train])
        norm[m] = np.clip((ev["v"].to_numpy()[m] - med) / iqr, -10, 10)
    ev = ev.assign(vnorm=norm)
    K = cfg["labs"]["max_events"]
    ev = ev.sort_values(["stay_id", "dt_hours"])
    ev["slot"] = ev.groupby("stay_id").cumcount()
    ev = ev[ev["slot"] < K]
    er = row_of.loc[ev["stay_id"]].to_numpy()
    es = ev["slot"].to_numpy()
    ev_item = np.zeros((n, K), dtype=np.int64)
    ev_val = np.zeros((n, K, 4), dtype=np.float32)
    ev_dt = np.zeros((n, K), dtype=np.float32)
    ev_item[er, es] = ev["item"].map(item_id).to_numpy()
    uln = ev["uln"].to_numpy()
    uln_known = np.isfinite(uln)
    above = np.where(uln_known, (ev["value"].to_numpy() > uln).astype(float), 0.0)
    ev_val[er, es] = np.stack([ev["vnorm"].to_numpy(), above, uln_known.astype(float),
                               ev["is_hist"].to_numpy()], axis=1)
    ev_dt[er, es] = ev["dt_hours"].to_numpy()

    if (ev_dt < -1e-6).any() or (ecg_dt < -1e-6).any():
        raise AssertionError("LEAKAGE: an input is time-stamped after the prediction time")

    t = lambda a, dt=None: torch.as_tensor(a) if dt is None else torch.as_tensor(a, dtype=dt)  # noqa: E731
    return HorizonData(
        stay_id=cohort["stay_id"].to_numpy(), subject_id=cohort["subject_id"].to_numpy(),
        split=cohort["split"].to_numpy(), y=t(cohort[cfg["train"]["label"]].to_numpy(np.float32)),
        ecg_bank=torch.from_numpy(bank), ecg_idx=t(ecg_idx), ecg_dt=t(ecg_dt), ecg_role=t(ecg_role),
        ecg_meas=t(meas), ecg_meas_mask=t(meas_mask.any(-1)), clin_x=t(X), clin_miss=t(miss),
        ev_item=t(ev_item), ev_val=t(ev_val), ev_dt=t(ev_dt), ev_mask=t(ev_item > 0),
        clin_names=clin_names, item_names=item_names)


def batch(data: HorizonData, rows: np.ndarray, device: torch.device) -> dict:
    r = torch.as_tensor(rows)
    idx = data.ecg_idx[r]
    present = idx >= 0
    flat = idx.clamp(min=0).reshape(-1)
    bank = data.ecg_bank
    ecg = bank[flat.to(bank.device)].to(device, non_blocking=True)
    ecg = ecg.view(len(rows), idx.shape[1], *bank.shape[1:]).float()
    out = {
        "ecg": ecg, "ecg_present": present.to(device), "ecg_dt": data.ecg_dt[r].to(device),
        "ecg_role": data.ecg_role[r].to(device), "ecg_meas": data.ecg_meas[r].to(device),
        "clin_x": data.clin_x[r].to(device), "clin_miss": data.clin_miss[r].to(device),
        "ev_item": data.ev_item[r].to(device), "ev_val": data.ev_val[r].to(device),
        "ev_dt": data.ev_dt[r].to(device), "ev_mask": data.ev_mask[r].to(device),
        "y": data.y[r].to(device),
    }
    return out


def load_meta(paths: Paths) -> dict:
    return read_json(paths.processed / "meta.json")
