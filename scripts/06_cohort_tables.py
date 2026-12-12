#!/usr/bin/env python
"""Step 06 (CPU server): Table 1 (cohort characteristics) and Table 2 (data availability per horizon).

No model outputs are used, so this can run at any time. Patient-level files are only read; the outputs are
aggregate tables with small-cell suppression (cells with 1..min_cell-1 stays are shown as "<min_cell").

  python scripts/06_cohort_tables.py
Outputs (results/<run_tag>/tables/):
  table1_characteristics.csv/.tex    by outcome (All / ACS / No ACS), plus missingness per variable
  table1_by_split.csv                same variables by split group (development / validation / test / temporal)
  table2_availability.csv/.tex       availability of each modality at T0 / T1 / T3 (all stays)
  table2_availability_by_split.csv   the same per split group
  audit_counts.csv                   counts behind the limitations paragraph (cohort entry route, ECG timing,
                                     ED departure before T3) per split group
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk import report as R  # noqa: E402
from acsrisk.common import Paths, base_parser, config_from_args, setup_logging  # noqa: E402

GROUPS = {"Development (train/select/calib)": ["train", "select", "calib"], "Validation": ["val"],
          "Random test": ["test"], "Temporal test": ["test_temporal"]}
HX = {"hx_hypertension": "Hypertension", "hx_diabetes": "Diabetes", "hx_dyslipidaemia": "Dyslipidaemia",
      "hx_prior_mi": "Prior myocardial infarction", "hx_cad": "Coronary artery disease",
      "hx_prior_pci_cabg": "Prior PCI or CABG", "hx_heart_failure": "Heart failure",
      "hx_atrial_fib": "Atrial fibrillation", "hx_ckd": "Chronic kidney disease", "hx_stroke_tia": "Stroke or TIA",
      "hx_pad": "Peripheral artery disease", "hx_smoking": "Smoking"}
MED = {"med_antiplatelet": "Antiplatelet", "med_anticoagulant": "Anticoagulant", "med_statin": "Statin",
       "med_beta_blocker": "Beta-blocker", "med_nitrate": "Nitrate", "med_acei_arb": "ACE inhibitor/ARB",
       "med_insulin": "Insulin", "med_oral_antidiabetic": "Oral antidiabetic"}


def race_group(s: pd.Series) -> pd.Series:          # identical to scripts/20_evaluate.py
    s = s.fillna("").str.upper()
    out = pd.Series("Other/unknown", index=s.index)
    for key, name in (("WHITE", "White"), ("BLACK", "Black"), ("ASIAN", "Asian"), ("HISPANIC", "Hispanic/Latino")):
        out[s.str.contains(key)] = name
    return out


class Fmt:
    def __init__(self, min_cell: int):
        self.m = min_cell

    def n_pct(self, mask: pd.Series, denom: int) -> str:
        k = int(mask.sum())
        if 0 < k < self.m:
            return f"<{self.m}"
        return f"{k:,} ({100 * k / max(denom, 1):.1f})"

    def med(self, v: pd.Series, dec: int = 1) -> str:
        v = v.dropna()
        if len(v) < self.m:
            return "--"
        return f"{v.median():.{dec}f} [{v.quantile(.25):.{dec}f}--{v.quantile(.75):.{dec}f}]"

    def miss(self, v: pd.Series) -> str:
        return f"{100 * v.isna().mean():.1f}"


def characteristics(d: pd.DataFrame, f: Fmt) -> list:
    """(label, value(g) -> str, missing(g) -> str | None)."""
    rows = [
        ("ED stays, n", lambda g: f"{len(g):,}", None),
        ("Patients, n", lambda g: f"{g.subject_id.nunique():,}", None),
        ("Age, years, median [IQR]", lambda g: f.med(g["age"]), lambda g: f.miss(g["age"])),
        ("Female sex, n (%)", lambda g: f.n_pct(g["sex"] == "F", len(g)), None),
    ]
    for r in ["White", "Black", "Hispanic/Latino", "Asian", "Other/unknown"]:
        rows.append((f"Race/ethnicity: {r}, n (%)", lambda g, r=r: f.n_pct(g["race_group"] == r, len(g)), None))
    rows += [
        ("Arrival by ambulance, n (%)", lambda g: f.n_pct(g["arrival_ambulance"] == 1, len(g)), None),
        ("Triage acuity ESI 1-2, n (%)", lambda g: f.n_pct(g["acuity"] <= 2, len(g)), lambda g: f.miss(g["acuity"])),
        ("Chest-pain chief complaint, n (%)", lambda g: f.n_pct(g["cc_chest_pain_c"] == 1, len(g)), None),
        ("Entered via early troponin only, n (%)",
         lambda g: f.n_pct((g["cc_chest_pain_c"] != 1) & (g["early_troponin"] == 1), len(g)), None),
        ("Heart rate at triage, /min, median [IQR]", lambda g: f.med(g["triage_heartrate"], 0),
         lambda g: f.miss(g["triage_heartrate"])),
        ("Systolic BP at triage, mmHg, median [IQR]", lambda g: f.med(g["triage_sbp"], 0),
         lambda g: f.miss(g["triage_sbp"])),
        ("SpO2 at triage, %, median [IQR]", lambda g: f.med(g["triage_o2sat"], 0), lambda g: f.miss(g["triage_o2sat"])),
        ("Pain score at triage, median [IQR]", lambda g: f.med(g["triage_pain"], 0), lambda g: f.miss(g["triage_pain"])),
    ]
    for col, name in HX.items():
        if col in d:
            rows.append((f"History: {name}, n (%)", lambda g, col=col: f.n_pct(g[col] == 1, len(g)), None))
    if "medrecon_done" in d:
        rows.append(("Medication reconciliation recorded by T3, n (%)",
                     lambda g: f.n_pct(g["medrecon_done"] == 1, len(g)), None))
    for col, name in MED.items():
        if col in d:
            rows.append((f"Home medication: {name}, n (%)", lambda g, col=col: f.n_pct(g[col] == 1, len(g)), None))
    rows += [
        (">=1 prior ECG (5 years), n (%)", lambda g: f.n_pct(g["n_prior_ecg"] > 0, len(g)), None),
        ("Troponin result by T3, n (%)", lambda g: f.n_pct(g["trop_n"] > 0, len(g)), None),
        ("First troponin T by T3, ng/mL, median [IQR]", lambda g: f.med(g["trop_first"], 2), None),
        ("Admitted to hospital, n (%)", lambda g: f.n_pct(g["hadm_id"].notna(), len(g)), None),
        ("Outcome: ACS, n (%)", lambda g: f.n_pct(g["label_acs"] == 1, len(g)), None),
        ("ACS coded as STEMI, n (%)", lambda g: f.n_pct(g["label_stemi"] == 1, len(g)), None),
        ("ACS as principal diagnosis, n (%)", lambda g: f.n_pct(g["label_acs_principal"] == 1, len(g)), None),
        ("Type-2 myocardial infarction (negative), n (%)", lambda g: f.n_pct(g["label_type2mi"] == 1, len(g)), None),
        ("30-day MACE, n (%)", lambda g: f.n_pct(g["label_mace30"] == 1, len(g)), None),
    ]
    return rows


def availability(c: pd.DataFrame, paths: Paths, horizons: list[str], links: pd.DataFrame) -> pd.DataFrame:
    """One row per stay x horizon with availability indicators."""
    out = []
    for h in horizons:
        ev = pd.read_parquet(paths.processed / f"events_{h}.parquet", columns=["stay_id", "item", "is_hist", "source"])
        cur = ev[(ev.source == "lab") & (ev.is_hist == 0)]
        hist = ev[(ev.source == "lab") & (ev.is_hist == 1)]
        vit = ev[ev.source == "vital"]
        st = pd.read_parquet(paths.processed / f"static_{h}.parquet",
                             columns=["stay_id", "triage_heartrate", "triage_sbp", "medrecon_done"])
        a = c[["stay_id", "split", "t_ecg_index", h]].copy()
        a["horizon"] = h
        a["ecg_index"] = (a["t_ecg_index"] <= a[h]).astype(int)
        L = links.merge(c[["stay_id", h]], on="stay_id")
        rep = L[(L.role == "current") & (L.ecg_time <= L[h])].groupby("stay_id").size()
        a["ecg_repeat"] = a.stay_id.map(rep).fillna(0)
        a["ecg_prior"] = a.stay_id.map(L[L.role == "prior"].groupby("stay_id").size()).fillna(0)
        a = a.merge(st, on="stay_id", how="left")
        a["triage"] = (a.triage_heartrate.notna() | a.triage_sbp.notna()).astype(int)
        a["vitals_ed"] = a.stay_id.isin(vit.stay_id).astype(int)
        a["lab_current"] = a.stay_id.isin(cur.stay_id).astype(int)
        tro = cur[cur["item"] == "troponin_t"].groupby("stay_id").size()
        a["trop_n"] = a.stay_id.map(tro).fillna(0)
        a["lab_hist"] = a.stay_id.isin(hist.stay_id).astype(int)
        a["n_events"] = a.stay_id.map(ev.groupby("stay_id").size()).fillna(0)
        a["n_current_lab"] = a.stay_id.map(cur.groupby("stay_id").size()).fillna(0)
        out.append(a)
    return pd.concat(out, ignore_index=True)


def avail_rows(f: Fmt):
    return [
        ("ECG: index ECG recorded by T, n (%)", lambda g: f.n_pct(g.ecg_index == 1, len(g))),
        ("ECG: >=1 repeat ECG of the visit by T, n (%)", lambda g: f.n_pct(g.ecg_repeat > 0, len(g))),
        ("ECG: >=1 prior ECG, n (%)", lambda g: f.n_pct(g.ecg_prior > 0, len(g))),
        ("Clinical: triage vital signs, n (%)", lambda g: f.n_pct(g.triage == 1, len(g))),
        ("Clinical: medication reconciliation by T, n (%)", lambda g: f.n_pct(g.medrecon_done == 1, len(g))),
        ("Events: >=1 ED vital-sign measurement by T, n (%)", lambda g: f.n_pct(g.vitals_ed == 1, len(g))),
        ("Events: >=1 current laboratory result by T, n (%)", lambda g: f.n_pct(g.lab_current == 1, len(g))),
        ("Events: >=1 troponin result by T, n (%)", lambda g: f.n_pct(g.trop_n >= 1, len(g))),
        ("Events: >=2 troponin results by T, n (%)", lambda g: f.n_pct(g.trop_n >= 2, len(g))),
        ("Events: >=1 historical laboratory value (1 year), n (%)", lambda g: f.n_pct(g.lab_hist == 1, len(g))),
        ("Current laboratory results per stay, median [IQR]", lambda g: f.med(g.n_current_lab, 0)),
        ("Event tokens per stay (labs + vitals), median [IQR]", lambda g: f.med(g.n_events, 0)),
    ]


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("06_cohort_tables", cfg, paths)
    f = Fmt(int(cfg["eval"]["min_cell"]))
    hs = list(cfg["cohort"]["horizons"])
    out = paths.results / "tables"
    out.mkdir(parents=True, exist_ok=True)

    c = pd.read_parquet(paths.processed / "cohort_final.parquet")
    links = pd.read_parquet(paths.processed / "ecg_links.parquet")
    links = links[links.stay_id.isin(c.stay_id)]
    st = pd.read_parquet(paths.processed / f"static_{hs[-1]}.parquet").drop(columns=["age"], errors="ignore")
    st = st.rename(columns={"cc_chest_pain": "cc_chest_pain_static"})
    ls = pd.read_parquet(paths.processed / f"labsum_{hs[-1]}.parquet")
    d = c.merge(st, on="stay_id", how="left").merge(ls, on="stay_id", how="left")
    d["race_group"] = race_group(d["race"])
    d["cc_chest_pain_c"] = d["cc_chest_pain"]                     # cohort-level flag (complaint regex)
    d["n_prior_ecg"] = d.stay_id.map(links[links.role == "prior"].groupby("stay_id").size()).fillna(0)
    d["trop_n"] = d["trop_n"].fillna(0)
    log.info("cohort: %d stays, %d patients", len(d), d.subject_id.nunique())

    # ---------------- Table 1
    rows = characteristics(d, f)
    by_out = {"All": d, "ACS": d[d.label_acs == 1], "No ACS": d[d.label_acs == 0]}
    t1 = pd.DataFrame([{"Characteristic": lab, **{k: fn(g) for k, g in by_out.items()},
                        "Missing (%)": (mf(d) if mf else "")} for lab, fn, mf in rows])
    t1.to_csv(out / "table1_characteristics.csv", index=False)
    R.latex_table(t1, "Characteristics of the study cohort by outcome. Clinical variables and medications as "
                  "available at T3; comorbidities from encounters before the index visit. Race/ethnicity "
                  f"was not a model input. Cells with fewer than {f.m} stays are suppressed.",
                  "tab:table1", out / "table1_characteristics.tex", "lcccc")
    by_split = {k: d[d.split.isin(v)] for k, v in GROUPS.items()}
    pd.DataFrame([{"Characteristic": lab, **{k: fn(g) for k, g in by_split.items()}} for lab, fn, _ in rows]) \
        .to_csv(out / "table1_by_split.csv", index=False)

    # ---------------- Table 2
    A = availability(c, paths, hs, links)
    ar = avail_rows(f)
    t2 = pd.DataFrame([{"Data available at prediction time": lab,
                        **{f"T{h[1:]}": fn(A[A.horizon == h]) for h in hs}} for lab, fn in ar])
    t2.to_csv(out / "table2_availability.csv", index=False)
    R.latex_table(t2, "Availability of each modality at the three prediction times (all 61{,}009 stays; "
                  "T0 = index ECG + 5 min, T1 = arrival + 1 h, T3 = arrival + 3 h). Laboratory results "
                  "count from their storage time.", "tab:availability", out / "table2_availability.tex", "lccc")
    rows2 = []
    for gname, sp in GROUPS.items():
        for h in hs:
            g = A[(A.horizon == h) & A.split.isin(sp)]
            rows2.append({"Split": gname, "Horizon": h, **{lab: fn(g) for lab, fn in ar}})
    pd.DataFrame(rows2).to_csv(out / "table2_availability_by_split.csv", index=False)

    # ---------------- audit counts (limitations paragraph)
    first_trop = {}
    for h in hs:
        ev = pd.read_parquet(paths.processed / f"events_{h}.parquet", columns=["stay_id", "item", "is_hist", "source"])
        first_trop[h] = set(ev[(ev.source == "lab") & (ev.is_hist == 0) & (ev["item"] == "troponin_t")].stay_id)
    aud = []
    for gname, sp in GROUPS.items():
        g = d[d.split.isin(sp)]
        trop_only = g[(g.cc_chest_pain_c != 1) & (g.early_troponin == 1)]
        aud.append({
            "Split": gname, "Stays": len(g),
            "Entered via early troponin only": len(trop_only),
            "  of these: no troponin result by T0": int((~trop_only.stay_id.isin(first_trop[hs[0]])).sum()),
            "  of these: no troponin result by T1": int((~trop_only.stay_id.isin(first_trop[hs[1]])).sum()),
            "Index ECG recorded after T1": int((g.t_ecg_index > g["T1"]).sum()),
            "ED departure before T3": int((g.outtime < g["T3"]).sum()),
            "Troponin result by T0": int(g.stay_id.isin(first_trop[hs[0]]).sum()),
            "Troponin result by T1": int(g.stay_id.isin(first_trop[hs[1]]).sum()),
            "Troponin result by T3": int(g.stay_id.isin(first_trop[hs[2]]).sum()),
        })
    aud = pd.DataFrame(aud)
    for col in aud.columns[2:]:
        aud[col] = aud[col].map(lambda k: f"<{f.m}" if 0 < k < f.m else k)
    aud.to_csv(out / "audit_counts.csv", index=False)

    log.info("Table 1:\n%s", t1.to_string(index=False))
    log.info("Table 2:\n%s", t2.to_string(index=False))
    log.info("audit counts:\n%s", aud.to_string(index=False))
    log.info("written to %s", out)


if __name__ == "__main__":
    main()
