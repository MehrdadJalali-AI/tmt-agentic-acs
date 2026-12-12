"""ECG preprocessing (docs/02_MODEL_SPEC.md §1) and sharded HDF5 storage.

Raw 12-lead 10 s 500 Hz WFDB records are read once, quality-checked, band-pass filtered,
resampled to 250 Hz, z-scored per lead, clipped and stored as float16 in a few large HDF5
shards, so training never touches the ~800k small files on the network share again.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

QC_OK = "ok"


def _lead_order(sig_names: list[str], wanted: list[str]) -> list[int]:
    lookup = {n.strip().lower(): i for i, n in enumerate(sig_names)}
    idx = []
    for lead in wanted:
        key = lead.lower()
        if key not in lookup:
            raise KeyError(f"lead {lead} missing (have {sig_names})")
        idx.append(lookup[key])
    return idx


def quality_check(x: np.ndarray, fs: int, qc: dict) -> str:
    """x: (n_samples, 12) in mV. Returns 'ok' or the first failure reason."""
    if not np.isfinite(x).all():
        return "nan"
    win = int(qc["flat_window_s"] * fs)
    n_win = x.shape[0] // win
    if n_win:
        w = x[: n_win * win].reshape(n_win, win, x.shape[1])
        if (w.std(axis=1) < qc["flat_std_mv"]).any():
            return "flat_lead"
    absx = np.abs(x)
    peak = absx.max(axis=0)
    sat = (absx >= 0.999 * peak[None, :]) & (peak[None, :] > 0)
    if (sat.mean(axis=0) > qc["saturation_frac"]).any():
        return "saturation"
    if (np.quantile(absx, qc["max_abs_quantile"], axis=0) > qc["max_abs_mv"]).any():
        return "amplitude"
    return QC_OK


def preprocess(x: np.ndarray, ecfg: dict) -> np.ndarray:
    """(n_samples, 12) mV at fs_in -> (12, n_samples_target) float16."""
    fs_in, fs_out = ecfg["fs_in"], ecfg["fs_target"]
    lo, hi = ecfg["bandpass_hz"]
    sos = signal.butter(ecfg["filter_order"], [lo, hi], btype="bandpass", fs=fs_in, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=0)
    g = np.gcd(int(fs_in), int(fs_out))
    y = signal.resample_poly(y, fs_out // g, fs_in // g, axis=0)
    n = ecfg["n_samples"]
    y = y[:n] if y.shape[0] >= n else np.pad(y, ((0, n - y.shape[0]), (0, 0)))
    mu = y.mean(axis=0, keepdims=True)
    sd = y.std(axis=0, keepdims=True)
    y = np.where(sd > 1e-6, (y - mu) / np.maximum(sd, 1e-6), 0.0)
    y = np.clip(y, -ecfg["clip_sd"], ecfg["clip_sd"])
    return y.T.astype(np.float16)


def process_record(args: tuple) -> tuple[int, np.ndarray | None, str]:
    """Worker: (study_id, record_base_path, ecg_cfg) -> (study_id, array|None, qc_reason)."""
    study_id, base, ecfg = args
    import wfdb  # imported in the worker

    try:
        sig, fields = wfdb.rdsamp(str(base))
    except Exception as exc:  # unreadable / missing file
        return study_id, None, f"read_error:{type(exc).__name__}"
    if int(round(fields["fs"])) != ecfg["fs_in"]:
        return study_id, None, f"fs_{fields['fs']}"
    try:
        sig = sig[:, _lead_order(fields["sig_name"], ecfg["leads"])]
    except KeyError:
        return study_id, None, "lead_mismatch"
    reason = quality_check(sig, ecfg["fs_in"], ecfg["qc"])
    if reason != QC_OK:
        return study_id, None, reason
    return study_id, preprocess(sig, ecfg), QC_OK


def shard_path(shard_dir: Path, i: int) -> Path:
    return shard_dir / f"ecg_{i:04d}.h5"


def shard_complete(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            return bool(f.attrs.get("complete", False))
    except OSError:
        return False


def write_shard(path: Path, study_ids: np.ndarray, arrays: list, reasons: list, ecfg: dict) -> None:
    tmp = path.with_suffix(".h5.tmp")
    n, L, T = len(study_ids), len(ecfg["leads"]), ecfg["n_samples"]
    with h5py.File(tmp, "w") as f:
        ds = f.create_dataset("ecg", shape=(n, L, T), dtype="float16", chunks=(1, L, T))
        for i, a in enumerate(arrays):
            if a is not None:
                ds[i] = a
        f.create_dataset("study_id", data=np.asarray(study_ids, dtype=np.int64))
        f.create_dataset("qc", data=np.array(reasons, dtype="S32"))
        f.attrs["complete"] = True
        f.attrs["fs"] = ecfg["fs_target"]
        f.attrs["leads"] = ",".join(ecfg["leads"])
    tmp.replace(path)


def build_index(shard_dir: Path) -> pd.DataFrame:
    """study_id -> (shard, row, qc) over all complete shards."""
    rows = []
    for p in sorted(shard_dir.glob("ecg_*.h5")):
        if not shard_complete(p):
            continue
        with h5py.File(p, "r") as f:
            sid = f["study_id"][:]
            qc = f["qc"][:].astype(str)
        rows.append(pd.DataFrame({"study_id": sid, "shard": p.name, "row": np.arange(len(sid)),
                                  "qc": qc}))
    if not rows:
        return pd.DataFrame(columns=["study_id", "shard", "row", "qc"])
    return pd.concat(rows, ignore_index=True).drop_duplicates("study_id", keep="last")


def load_ecgs(shard_dir: Path, index: pd.DataFrame, study_ids: np.ndarray) -> np.ndarray:
    """Load the requested study_ids (in that order) into one float16 array (n, 12, T)."""
    idx = index.set_index("study_id").loc[study_ids]
    out = None
    for shard, grp in idx.reset_index().groupby("shard"):
        pos = grp.index.to_numpy()
        rows = grp["row"].to_numpy()
        order = np.argsort(rows)
        with h5py.File(shard_dir / shard, "r") as f:
            ds = f["ecg"]
            if len(rows) > 0.3 * ds.shape[0]:       # mostly needed: one contiguous read is much faster
                data = ds[:][rows[order]]
            else:
                data = ds[rows[order]]
        if out is None:
            out = np.zeros((len(study_ids),) + data.shape[1:], dtype=np.float16)
        out[pos[order]] = data
    return out
