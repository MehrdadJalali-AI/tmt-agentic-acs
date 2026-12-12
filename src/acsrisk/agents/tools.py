"""Deterministic clinical tools (docs/02 §5.2) producing interpretable, traceable evidence.

ECG tool: median beat per lead from the RAW waveform (mV) -> ST deviation at J+60 ms, ST-elevation /
ST-depression flags following the 4th Universal Definition thresholds (approximation: automatic
fiducials, no manual over-read), LBBB/paced flag from machine statements.
Lab tool: troponin first/second/delta/ULN ratio, eGFR (CKD-EPI 2021), abnormal-lab counts.
Clinical tool: risk-factor count, known atherosclerotic disease, haemodynamic flags.
HEART-like score: modified HEART without the History component (not available in MIMIC).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import signal

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ADJACENT = [("II", "III"), ("III", "aVF"), ("II", "aVF"), ("I", "aVL"), ("V5", "V6"), ("V4", "V5"),
            ("V1", "V2"), ("V2", "V3"), ("V3", "V4"), ("I", "V6"), ("aVL", "I")]
TERRITORY = {"inferior": ["II", "III", "aVF"], "lateral": ["I", "aVL", "V5", "V6"],
             "anterior": ["V1", "V2", "V3", "V4"]}


# ----------------------------------------------------------------------------- ECG
def _median_beat(x: np.ndarray, fs: int, tcfg: dict):
    """x: (n, 12) mV. Returns (beat (W, 12), fiducial index, n_beats) or (None, None, n)."""
    lo, hi = tcfg["bandpass_hz"]
    sos = signal.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=0)
    env = np.abs(np.diff(y, axis=0)).sum(axis=1)
    k = max(1, int(0.04 * fs))
    env = np.convolve(env, np.ones(k) / k, mode="same")
    peaks, _ = signal.find_peaks(env, distance=int(0.3 * fs), height=0.4 * np.percentile(env, 99))
    w0, w1 = (int(v * fs / 1000) for v in tcfg["beat_window_ms"])
    peaks = peaks[(peaks + w0 >= 0) & (peaks + w1 < len(y))]
    if len(peaks) < tcfg["min_beats"]:
        return None, None, len(peaks)
    # refine the fiducial to the maximum absolute deflection of the summed lead signal near each peak
    s = np.abs(y).sum(axis=1)
    r = int(0.05 * fs)
    peaks = np.array([p - r + int(np.argmax(s[max(p - r, 0):p + r])) for p in peaks])
    peaks = peaks[(peaks + w0 >= 0) & (peaks + w1 < len(y))]
    beats = np.stack([y[p + w0:p + w1] for p in peaks])
    return np.median(beats, axis=0), -w0, len(peaks)


def ecg_measure(args) -> dict:
    """Worker: (study_id, record_path, tcfg, qrs_ms) -> dict of ST features in mV (NaN if not measurable)."""
    study_id, path, tcfg, qrs_ms = args
    out = {"study_id": study_id, "tool_ok": 0, "n_beats": 0}
    try:
        import wfdb
        sig, fields = wfdb.rdsamp(str(path))
        names = {n.strip().lower(): i for i, n in enumerate(fields["sig_name"])}
        x = sig[:, [names[lead.lower()] for lead in LEADS]]
        fs = int(round(fields["fs"]))
    except Exception:
        return out
    if not np.isfinite(x).all():
        return out
    beat, fid, nb = _median_beat(x, fs, tcfg)
    out["n_beats"] = nb
    if beat is None:
        return out
    b0, b1 = (fid + int(v * fs / 1000) for v in tcfg["baseline_window_ms"])
    base = np.median(beat[b0:b1], axis=0)
    qrs = qrs_ms if np.isfinite(qrs_ms) and 60 <= qrs_ms <= 200 else tcfg["default_qrs_ms"]
    j = fid + int((qrs / 2) * fs / 1000)
    st_idx = j + int(tcfg["st_offset_ms"] * fs / 1000)
    if st_idx >= len(beat):
        return out
    st = beat[st_idx] - base
    for i, lead in enumerate(LEADS):
        out[f"st_{lead}"] = float(st[i])
    out["tool_ok"] = 1
    return out


def st_flags(st: pd.DataFrame, sex_male: pd.Series, age: pd.Series, tcfg: dict) -> pd.DataFrame:
    """ST-elevation / depression in >= 2 adjacent leads (4th UDMI thresholds; aVR excluded)."""
    t = tcfg["ste_mv"]
    v23 = np.where(sex_male.to_numpy() == 1, np.where(age.to_numpy() >= 40, t["v2v3_men_ge40"], t["v2v3_men_lt40"]),
                   t["v2v3_women"])
    above = {}
    below = {}
    for lead in LEADS:
        if lead == "aVR":
            continue
        thr = v23 if lead in ("V2", "V3") else t["default"]
        v = st[f"st_{lead}"].to_numpy()
        above[lead] = v >= thr
        below[lead] = v <= -tcfg["std_mv"]
    ste = np.zeros(len(st), bool)
    std = np.zeros(len(st), bool)
    for a, b in ADJACENT:
        ste |= above[a] & above[b]
        std |= below[a] & below[b]
    out = pd.DataFrame({"study_id": st["study_id"].to_numpy(), "ste_flag": ste.astype(float),
                        "std_flag": std.astype(float)})
    vals = st[[f"st_{lead}" for lead in LEADS if lead != "aVR"]].to_numpy()
    out["st_max_elev_mv"] = np.nanmax(vals, axis=1)
    out["st_max_depr_mv"] = np.nanmin(vals, axis=1)
    terr = []
    for i in range(len(st)):
        hits = [name for name, leads in TERRITORY.items()
                if sum(above[lead][i] for lead in leads) >= 2]
        terr.append(",".join(hits))
    out["ste_territory"] = terr
    bad = st["tool_ok"].to_numpy() == 0
    out.loc[bad, ["ste_flag", "std_flag", "st_max_elev_mv", "st_max_depr_mv"]] = np.nan
    return out


def statement_flags(mm: pd.DataFrame, tcfg: dict) -> pd.DataFrame:
    """Machine-statement flags (available at ECG acquisition; cardiologist reports are never used)."""
    rep = [c for c in mm.columns if re.fullmatch(r"report_\d+", c)]
    text = mm[rep].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    out = pd.DataFrame({"study_id": mm["study_id"]})
    for name, rx in tcfg["statement_regex"].items():
        out[f"stmt_{name}"] = text.str.contains(re.compile(rx)).astype(float)
    return out


# ----------------------------------------------------------------------------- labs / clinical
def egfr_ckdepi2021(scr_mg_dl, age, female):
    scr, age, female = (np.asarray(v, dtype=float) for v in (scr_mg_dl, age, female))
    k = np.where(female == 1, 0.7, 0.9)
    a = np.where(female == 1, -0.241, -0.302)
    r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(female == 1, 1.012, 1.0)


def lab_tool(c: pd.DataFrame, labsum: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    cur = events[(events["source"] == "lab") & (events["is_hist"] == 0)].sort_values("dt_hours")
    last = cur.groupby(["stay_id", "item"])["value"].first().unstack()
    above = cur.assign(a=(cur["value"] > cur["uln"]).astype(float)).groupby("stay_id")["a"].sum()
    out = c[["stay_id", "age", "sex"]].merge(labsum, on="stay_id", how="left")
    scr = last["creatinine"].reindex(out["stay_id"]).to_numpy() if "creatinine" in last else np.full(len(out), np.nan)
    out["egfr"] = egfr_ckdepi2021(scr, out["age"], (out["sex"] == "F").astype(float))
    out["n_labs_above_uln"] = above.reindex(out["stay_id"]).fillna(0).to_numpy()
    for item in ("hemoglobin", "potassium", "ntprobnp", "d_dimer", "lactate"):
        out[f"last_{item}"] = last[item].reindex(out["stay_id"]).to_numpy() if item in last else np.nan
    return out.drop(columns=["age", "sex"])


def clinical_tool(static: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    s = static.copy()
    rf = ["hx_hypertension", "hx_diabetes", "hx_dyslipidaemia", "hx_smoking"]
    s["n_risk_factors"] = s[[c for c in rf if c in s]].sum(axis=1)
    known = [c for c in ("hx_cad", "hx_prior_mi", "hx_prior_pci_cabg", "hx_stroke_tia", "hx_pad") if c in s]
    s["known_atherosclerosis"] = (s[known].sum(axis=1) > 0).astype(float)
    vit = events[events["source"] == "vital"].sort_values("dt_hours").groupby(["stay_id", "item"])["value"].first().unstack()
    for v, tri in (("sbp", "triage_sbp"), ("heartrate", "triage_heartrate"), ("o2sat", "triage_o2sat")):
        col = f"vital_{v}"
        last = vit[col].reindex(s["stay_id"]).to_numpy() if col in vit else np.full(len(s), np.nan)
        s[f"last_{v}"] = np.where(np.isfinite(last), last, s[tri].to_numpy())
    s["hypotension"] = (s["last_sbp"] < 90).astype(float)
    s["tachycardia"] = (s["last_heartrate"] > 100).astype(float)
    s["hypoxia"] = (s["last_o2sat"] < 90).astype(float)
    keep = ["stay_id", "age", "sex_male", "n_risk_factors", "known_atherosclerosis", "last_sbp", "last_heartrate",
            "last_o2sat", "hypotension", "tachycardia", "hypoxia", "acuity", "cc_chest_pain"]
    return s[[k for k in keep if k in s]]


def modified_heart(ecg: pd.DataFrame, clin: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """HEART without History (H=0): E, A, R, T components from data available at T."""
    d = clin[["stay_id", "age", "n_risk_factors", "known_atherosclerosis"]].merge(
        ecg[["stay_id", "ste_flag", "std_flag", "stmt_lbbb_or_paced"]], on="stay_id", how="left").merge(
        lab[["stay_id", "trop_max_over_uln"]], on="stay_id", how="left")
    e = np.where((d["ste_flag"] == 1) | (d["std_flag"] == 1), 2, np.where(d["stmt_lbbb_or_paced"] == 1, 1, 0))
    a = np.where(d["age"] >= 65, 2, np.where(d["age"] >= 45, 1, 0))
    r = np.where((d["n_risk_factors"] >= 3) | (d["known_atherosclerosis"] == 1), 2,
                 np.where(d["n_risk_factors"] >= 1, 1, 0))
    tr = d["trop_max_over_uln"]
    t = np.where(tr > 3, 2, np.where(tr > 1, 1, 0))
    return pd.DataFrame({"stay_id": d["stay_id"], "heart_E": e, "heart_A": a, "heart_R": r, "heart_T": t,
                         "heart_mod": e + a + r + t, "heart_trop_missing": tr.isna().astype(float)})
