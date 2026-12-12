"""Clinical and laboratory features with strict availability-time rules (docs/01 §5).

Leakage rules implemented here:
  * labs: available when ``storetime`` <= prediction time T (never charttime)
  * ED vitals / home meds: ``charttime`` <= T
  * comorbidities: only encounters that ENDED before ED arrival (no index-encounter codes)
  * nothing from the future, cardiologist reports are never read
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from acsrisk.common import Paths
from acsrisk.mimic import code_matches, compile_regex, norm_icd, read_csv

TRANSPORTS = ["AMBULANCE", "WALK IN", "HELICOPTER", "OTHER", "UNKNOWN"]
CC_FLAGS = {
    "cc_chest_pain": r"(chest pain|\bcp\b|chest pressure|chest tightness|angina|chest discomfort)",
    "cc_dyspnoea": r"(dyspnea|\bsob\b|shortness of breath)",
    "cc_diaphoresis": r"(diaphoresis|sweat)",
    "cc_syncope": r"(syncope|presyncope)",
    "cc_palpitations": r"(palpitation)",
    "cc_epigastric": r"(epigastric|abd pain|abdominal pain)",
    "cc_jaw_arm": r"(jaw pain|arm pain|left arm)",
    "cc_nausea": r"(nausea|vomit)",
}


def _pain_to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce").where(
        lambda x: (x >= 0) & (x <= 10))


def triage_features(c: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    tri = read_csv(paths.ed("triage"), usecols=["stay_id", "temperature", "heartrate", "resprate", "o2sat",
                                                "sbp", "dbp", "pain", "acuity", "chiefcomplaint"])
    tri = tri[tri["stay_id"].isin(c["stay_id"])]
    out = c[["stay_id", "age", "sex", "arrival_transport"]].merge(tri, on="stay_id", how="left")
    f = pd.DataFrame({"stay_id": out["stay_id"]})
    f["age"] = out["age"].astype(float)
    f["sex_male"] = (out["sex"] == "M").astype(float)
    tr = out["arrival_transport"].fillna("UNKNOWN").str.upper()
    for t in TRANSPORTS:
        f[f"arrival_{t.lower().replace(' ', '_')}"] = (tr == t).astype(float)
    f["acuity"] = pd.to_numeric(out["acuity"], errors="coerce")
    for v in ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"):
        f[f"triage_{v}"] = pd.to_numeric(out[v], errors="coerce")
    f["triage_pain"] = _pain_to_num(out["pain"])
    cc = out["chiefcomplaint"].fillna("").str.lower()
    for name, rx in CC_FLAGS.items():
        f[name] = cc.str.contains(compile_regex(rx)).astype(float)
    return f


def prior_comorbidities(c: pd.DataFrame, paths: Paths, cfg: dict) -> pd.DataFrame:
    """Flags from encounters that ended before index arrival (hospital discharge or ED departure)."""
    adm = read_csv(paths.hosp("admissions"), usecols=["subject_id", "hadm_id", "dischtime"],
                   parse_dates=["dischtime"])
    adm = adm[adm["subject_id"].isin(c["subject_id"])]
    hdx = read_csv(paths.hosp("diagnoses_icd"), usecols=["hadm_id", "icd_code", "icd_version"])
    hdx = hdx.merge(adm, on="hadm_id")[["subject_id", "dischtime", "icd_code", "icd_version"]]
    hdx = hdx.rename(columns={"dischtime": "t_end"})
    eds = read_csv(paths.ed("edstays"), usecols=["subject_id", "stay_id", "outtime"], parse_dates=["outtime"])
    eds = eds[eds["subject_id"].isin(c["subject_id"])]
    edx = read_csv(paths.ed("diagnosis"), usecols=["stay_id", "icd_code", "icd_version"])
    edx = edx.merge(eds, on="stay_id")[["subject_id", "outtime", "icd_code", "icd_version"]]
    edx = edx.rename(columns={"outtime": "t_end"})
    dx = pd.concat([hdx, edx], ignore_index=True)
    dx["code"] = norm_icd(dx["icd_code"])
    res = c[["stay_id"]].copy()
    for name, codes in cfg["comorbidities"].items():
        m = code_matches(dx["code"], dx["icd_version"], icd10_prefixes=codes["icd10"], icd9_prefixes=codes["icd9"])
        d = dx.loc[m, ["subject_id", "t_end"]]
        j = c[["stay_id", "subject_id", "t_arr"]].merge(d, on="subject_id")
        hit = j.loc[j["t_end"] < j["t_arr"], "stay_id"].unique()          # strictly before arrival
        res[f"hx_{name}"] = res["stay_id"].isin(hit).astype(float)
    return res


def home_medications(c: pd.DataFrame, paths: Paths, cfg: dict, horizon: str) -> pd.DataFrame:
    med = read_csv(paths.ed("medrecon"), usecols=["stay_id", "charttime", "name"], parse_dates=["charttime"])
    med = med.merge(c[["stay_id", horizon]], on="stay_id")
    med = med[med["charttime"] <= med[horizon]]
    name = med["name"].fillna("").str.lower()
    res = c[["stay_id"]].copy()
    for group, rx in cfg["medications"].items():
        hit = med.loc[name.str.contains(compile_regex(rx)), "stay_id"].unique()
        res[f"med_{group}"] = res["stay_id"].isin(hit).astype(float)
    res["medrecon_done"] = res["stay_id"].isin(med["stay_id"]).astype(float)
    return res


def lab_events(c: pd.DataFrame, labs: pd.DataFrame, cfg: dict, horizon: str) -> pd.DataFrame:
    """Long event table of labs with storetime <= T (current visit + history lookback)."""
    item2name = {i: n for n, ids in cfg["labs"]["items"].items() for i in ids}
    look = pd.Timedelta(days=cfg["labs"]["history_lookback_days"])
    avail = cfg["labs"]["availability_column"]
    j = c[["stay_id", "subject_id", "t_arr", horizon]].merge(labs, on="subject_id")
    j = j[j[avail].notna() & (j[avail] <= j[horizon]) & (j["charttime"] >= j["t_arr"] - look)
          & j["valuenum"].notna()]
    ev = pd.DataFrame({
        "stay_id": j["stay_id"].to_numpy(),
        "item": j["itemid"].map(item2name).to_numpy(),
        "value": j["valuenum"].to_numpy(dtype=float),
        "uln": j["ref_range_upper"].to_numpy(dtype=float),
        "is_hist": (j["charttime"] < j["t_arr"]).astype(float).to_numpy(),
        "available_time": j[avail].to_numpy(),
        "dt_hours": ((j[horizon] - j[avail]).dt.total_seconds() / 3600.0).to_numpy(),
        "source": "lab",
    })
    return ev


def vital_events(c: pd.DataFrame, paths: Paths, cfg: dict, horizon: str) -> pd.DataFrame:
    items = cfg["vitals"]["items"]
    vs = read_csv(paths.ed("vitalsign"), usecols=["stay_id", "charttime", *items], parse_dates=["charttime"])
    vs = vs.merge(c[["stay_id", "t_arr", horizon]], on="stay_id")
    vs = vs[vs["charttime"] <= vs[horizon]]
    long = vs.melt(id_vars=["stay_id", "t_arr", horizon, "charttime"], value_vars=items,
                   var_name="item", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long[long["value"].notna()]
    return pd.DataFrame({
        "stay_id": long["stay_id"].to_numpy(), "item": "vital_" + long["item"].astype(str),
        "value": long["value"].to_numpy(dtype=float), "uln": np.nan, "is_hist": 0.0,
        "available_time": long["charttime"].to_numpy(),
        "dt_hours": ((long[horizon] - long["charttime"]).dt.total_seconds() / 3600.0).to_numpy(),
        "source": "vital",
    })


def cap_events(ev: pd.DataFrame, max_events: int) -> pd.DataFrame:
    ev = ev.sort_values(["stay_id", "dt_hours"])            # most recent first
    return ev.groupby("stay_id", sort=False).head(max_events).reset_index(drop=True)


def troponin_summary(c: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Interpretable troponin features at T (used by baselines and the lab agent tools)."""
    t = ev[(ev["item"] == "troponin_t") & (ev["is_hist"] == 0)].sort_values(["stay_id", "available_time"])
    g = t.groupby("stay_id")
    first = g.nth(0).set_index("stay_id")
    second = g.nth(1).set_index("stay_id")
    res = c[["stay_id"]].set_index("stay_id")
    res["trop_n"] = g.size().reindex(res.index).fillna(0)
    res["trop_first"] = first["value"].reindex(res.index)
    res["trop_first_above_uln"] = (first["value"] > first["uln"]).astype(float).reindex(res.index)
    res["trop_second"] = second["value"].reindex(res.index)
    res["trop_delta_abs"] = res["trop_second"] - res["trop_first"]
    res["trop_delta_rel"] = res["trop_delta_abs"] / res["trop_first"].where(res["trop_first"] > 0)
    dt = (second["available_time"] - first.reindex(second.index)["available_time"]).dt.total_seconds() / 3600
    res["trop_interval_h"] = dt.reindex(res.index)
    res["trop_max"] = g["value"].max().reindex(res.index)
    res["trop_max_over_uln"] = (g["value"].max() / g["uln"].max()).reindex(res.index)
    return res.reset_index()
