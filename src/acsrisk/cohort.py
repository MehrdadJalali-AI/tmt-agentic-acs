"""Cohort, prediction times and labels (docs/01_COHORT_AND_LABELS.md §2–4)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from acsrisk.common import Paths
from acsrisk.mimic import code_matches, compile_regex, norm_icd, read_csv

MIN = pd.Timedelta(minutes=1)


def adult_ed_stays(paths: Paths, cfg: dict) -> pd.DataFrame:
    ed = read_csv(paths.ed("edstays"), usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime",
                                                "race", "arrival_transport", "disposition"],
                  parse_dates=["intime", "outtime"])
    pt = read_csv(paths.hosp("patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year",
                                                   "anchor_year_group", "dod"], parse_dates=["dod"])
    df = ed.merge(pt, on="subject_id", how="inner")
    df["age"] = df["anchor_age"] + (df["intime"].dt.year - df["anchor_year"])
    df = df[(df["age"] >= cfg["cohort"]["min_age"]) & df["disposition"].notna()].copy()
    return df.rename(columns={"intime": "t_arr", "gender": "sex"})


def attach_index_ecg(stays: pd.DataFrame, records: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lo, hi = cfg["cohort"]["index_ecg_window_min"]
    m = stays[["stay_id", "subject_id", "t_arr"]].merge(records[["subject_id", "study_id", "ecg_time"]],
                                                         on="subject_id")
    m = m[(m["ecg_time"] >= m["t_arr"] + lo * MIN) & (m["ecg_time"] <= m["t_arr"] + hi * MIN)]
    first = m.sort_values(["stay_id", "ecg_time", "study_id"]).drop_duplicates("stay_id")
    first = first.rename(columns={"study_id": "index_study_id", "ecg_time": "t_ecg_index"})
    return stays.merge(first[["stay_id", "index_study_id", "t_ecg_index"]], on="stay_id", how="inner")


def suspected_acs(stays: pd.DataFrame, paths: Paths, labs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    tri = read_csv(paths.ed("triage"), usecols=["stay_id", "chiefcomplaint"])
    s = stays.merge(tri, on="stay_id", how="left")
    cc = s["chiefcomplaint"].fillna("").str.lower()
    s["cc_chest_pain"] = cc.str.contains(compile_regex(cfg["cohort"]["chest_pain_regex"]))
    s["cc_broad"] = cc.str.contains(compile_regex(cfg["cohort"]["broad_regex"]))
    trop_ids = cfg["labs"]["items"]["troponin_t"]
    trop = labs[labs["itemid"].isin(trop_ids)][["subject_id", "charttime"]]
    h = cfg["cohort"]["include_if_troponin_within_h"]
    t = s[["stay_id", "subject_id", "t_arr"]].merge(trop, on="subject_id")
    t = t[(t["charttime"] >= t["t_arr"]) & (t["charttime"] <= t["t_arr"] + pd.Timedelta(hours=h))]
    s["early_troponin"] = s["stay_id"].isin(t["stay_id"])
    key = "cc_chest_pain" if cfg["cohort"]["definition"] == "primary" else "cc_broad"
    s = s[s[key] | s["early_troponin"]].drop(columns=["chiefcomplaint"])
    return s


def dedup(stays: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = stays.sort_values(["subject_id", "t_arr"]).copy()
    prev = s.groupby("subject_id")["t_arr"].shift(1)
    keep = prev.isna() | (s["t_arr"] > prev + pd.Timedelta(hours=cfg["cohort"]["dedup_hours"]))
    return s[keep]


def add_horizons(c: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    for name, h in cfg["cohort"]["horizons"].items():
        ref = c["t_ecg_index"] if h["ref"] == "index_ecg" else c["t_arr"]
        c[name] = ref + h["offset_min"] * MIN
    return c


def encounter_labels(c: pd.DataFrame, paths: Paths, cfg: dict) -> pd.DataFrame:
    L = cfg["labels"]
    edx = read_csv(paths.ed("diagnosis"), usecols=["stay_id", "seq_num", "icd_code", "icd_version"])
    edx = edx[edx["stay_id"].isin(c["stay_id"])]
    hdx = read_csv(paths.hosp("diagnoses_icd"), usecols=["hadm_id", "seq_num", "icd_code", "icd_version"])
    hdx = hdx.merge(c[["stay_id", "hadm_id"]].dropna(), on="hadm_id")
    dx = pd.concat([edx.assign(src="ed"), hdx.drop(columns="hadm_id").assign(src="hosp")], ignore_index=True)
    dx["code"] = norm_icd(dx["icd_code"])
    acs = code_matches(dx["code"], dx["icd_version"], icd10_prefixes=L["acs_icd10_prefixes"],
                       icd9_exact=L["acs_icd9_codes"])
    t2 = code_matches(dx["code"], dx["icd_version"], icd10_exact=L["type2_mi_icd10"])
    stemi = code_matches(dx["code"], dx["icd_version"], icd10_prefixes=L["stemi_icd10_prefixes"],
                         icd9_exact=L["stemi_icd9_codes"])
    first = dx["seq_num"] == 1
    dx = dx.assign(acs=acs & ~t2, t2=t2, stemi=stemi, acs_primary=(acs & ~t2) & first)
    agg = dx.groupby("stay_id")[["acs", "t2", "stemi", "acs_primary"]].max().astype(int)
    agg.columns = ["label_acs", "label_type2mi", "label_stemi", "label_acs_principal"]
    c = c.merge(agg, left_on="stay_id", right_index=True, how="left")
    for col in agg.columns:
        c[col] = c[col].fillna(0).astype(int)
    return c


def mace30(c: pd.DataFrame, paths: Paths, cfg: dict) -> pd.Series:
    L = cfg["labels"]
    window = pd.Timedelta(days=L["mace_days"])
    adm = read_csv(paths.hosp("admissions"), usecols=["subject_id", "hadm_id", "admittime", "deathtime"],
                   parse_dates=["admittime", "deathtime"])
    adm = adm[adm["subject_id"].isin(c["subject_id"])]
    hdx = read_csv(paths.hosp("diagnoses_icd"), usecols=["hadm_id", "icd_code", "icd_version"])
    hdx = hdx[hdx["hadm_id"].isin(adm["hadm_id"])]
    hdx["code"] = norm_icd(hdx["icd_code"])
    mi_hadm = hdx.loc[code_matches(hdx["code"], hdx["icd_version"], icd10_prefixes=L["mi_icd10_prefixes"],
                                   icd9_prefixes=L["mi_icd9_prefixes"]), "hadm_id"].unique()
    base = c[["stay_id", "subject_id", "hadm_id", "t_arr", "dod"]]
    a = base.merge(adm, on="subject_id", suffixes=("", "_a"))
    in_win = (a["admittime"] > a["t_arr"]) & (a["admittime"] <= a["t_arr"] + window)
    new_mi = a[in_win & (a["hadm_id_a"] != a["hadm_id"]) & a["hadm_id_a"].isin(mi_hadm)]["stay_id"]
    died_adm = a[(a["deathtime"] > a["t_arr"]) & (a["deathtime"] <= a["t_arr"] + window)]["stay_id"]
    pr = read_csv(paths.hosp("procedures_icd"), usecols=["subject_id", "chartdate", "icd_code", "icd_version"],
                  parse_dates=["chartdate"])
    pr = pr[pr["subject_id"].isin(c["subject_id"])]
    pr["code"] = norm_icd(pr["icd_code"])
    pr = pr[code_matches(pr["code"], pr["icd_version"], icd10_prefixes=L["pci_cabg_icd10pcs_prefixes"],
                         icd9_prefixes=L["pci_cabg_icd9_prefixes"])]
    p = base.merge(pr[["subject_id", "chartdate"]], on="subject_id")
    revasc = p[(p["chartdate"] >= p["t_arr"].dt.normalize()) & (p["chartdate"] <= p["t_arr"] + window)]["stay_id"]
    died = base[(base["dod"].notna()) & (base["dod"] >= base["t_arr"].dt.normalize())
                & (base["dod"] <= base["t_arr"] + window)]["stay_id"]
    events = set(new_mi) | set(died_adm) | set(revasc) | set(died)
    return (c["stay_id"].isin(events) | (c["label_acs"] == 1)).astype(int)


def ecg_links(c: pd.DataFrame, records: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """All ECGs a stay may use: prior (lookback) + current visit up to the latest horizon."""
    lookback = pd.Timedelta(days=365 * cfg["cohort"]["prior_ecg_lookback_years"])
    lo = cfg["cohort"]["index_ecg_window_min"][0]
    t_max = c[list(cfg["cohort"]["horizons"])].max(axis=1)
    base = c[["stay_id", "subject_id", "t_arr", "index_study_id"]].assign(t_max=t_max)
    m = base.merge(records[["subject_id", "study_id", "ecg_time"]], on="subject_id")
    m = m[(m["ecg_time"] >= m["t_arr"] - lookback) & (m["ecg_time"] <= m["t_max"])]
    m["role"] = np.where(m["study_id"] == m["index_study_id"], "index",
                         np.where(m["ecg_time"] < m["t_arr"] + lo * MIN, "prior", "current"))
    return m[["stay_id", "study_id", "ecg_time", "role"]].reset_index(drop=True)


def subsample_subjects(c: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if not n:
        return c
    subjects = np.sort(c["subject_id"].unique())
    rng = np.random.default_rng(seed)
    keep = rng.choice(subjects, size=min(n, len(subjects)), replace=False)
    return c[c["subject_id"].isin(keep)]


def flow_row(name: str, df: pd.DataFrame) -> dict:
    return {"step": name, "stays": int(len(df)), "patients": int(df["subject_id"].nunique())}


def log_prevalence(logger: logging.Logger, c: pd.DataFrame) -> None:
    for col in ("label_acs", "label_mace30", "label_type2mi", "label_stemi"):
        if col in c:
            logger.info("%s positives=%d (%.2f%%)", col, int(c[col].sum()), 100 * c[col].mean())
