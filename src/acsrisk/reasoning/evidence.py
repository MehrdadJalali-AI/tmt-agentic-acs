"""Builds the agents' structured evidence (docs/02 §5.3 schema) for one stay from tool features."""

from __future__ import annotations

import numpy as np

# name -> (agent, label, unit, rule giving direction "up" (raises ACS suspicion) / "down" / "neutral", salient rule)
SPEC = {
    "ecg": [
        ("ste_flag", "ST elevation in >=2 adjacent leads (automated, 4th UDMI thresholds)", "", lambda v: v == 1, lambda v: v == 1),
        ("std_flag", "ST depression in >=2 adjacent leads (automated)", "", lambda v: v == 1, lambda v: v == 1),
        ("st_max_elev_mv", "Largest ST elevation", "mV", lambda v: v >= 0.1, lambda v: v >= 0.1),
        ("st_max_depr_mv", "Largest ST depression", "mV", lambda v: v <= -0.05, lambda v: v <= -0.05),
        ("delta_st_max_elev_mv", "Largest ST increase vs prior ECG", "mV", lambda v: v >= 0.1, lambda v: v >= 0.1),
        ("stmt_lbbb_or_paced", "LBBB or paced rhythm (machine statement)", "", lambda v: v == 1, lambda v: v == 1),
        ("mm_hr", "Heart rate on ECG", "/min", lambda v: v > 100, lambda v: v > 100),
        ("mm_qtc", "QTc", "ms", lambda v: v > 500, lambda v: False),
    ],
    "clin": [
        ("age", "Age", "years", lambda v: v >= 65, lambda v: v >= 65),
        ("sex_male", "Male sex", "", lambda v: v == 1, lambda v: False),
        ("cc_chest_pain", "Chest-pain chief complaint", "", lambda v: v == 1, lambda v: v == 1),
        ("n_risk_factors", "Number of recorded risk factors (HTN, DM, dyslipidaemia, smoking)", "", lambda v: v >= 3, lambda v: v >= 2),
        ("known_atherosclerosis", "Known atherosclerotic disease (CAD/MI/PCI/CABG/stroke/PAD)", "", lambda v: v == 1, lambda v: v == 1),
        ("last_sbp", "Systolic blood pressure", "mmHg", lambda v: v < 90, lambda v: v < 90),
        ("last_heartrate", "Heart rate", "/min", lambda v: v > 100, lambda v: v > 100),
        ("last_o2sat", "Oxygen saturation", "%", lambda v: v < 90, lambda v: v < 90),
    ],
    "lab": [
        ("trop_n", "Troponin measurements available", "", lambda v: False, lambda v: False),
        ("trop_first", "First troponin T", "ng/mL", lambda v: False, lambda v: False),
        ("trop_first_above_uln", "First troponin above upper reference limit", "", lambda v: v == 1, lambda v: v == 1),
        ("trop_second", "Second troponin T", "ng/mL", lambda v: False, lambda v: False),
        ("trop_delta_abs", "Troponin change (second minus first)", "ng/mL", lambda v: v > 0, lambda v: v > 0),
        ("trop_interval_h", "Hours between troponin results", "h", lambda v: False, lambda v: False),
        ("trop_max_over_uln", "Highest troponin as multiple of upper reference limit", "x ULN", lambda v: v > 1, lambda v: v > 1),
        ("egfr", "eGFR (CKD-EPI 2021)", "mL/min/1.73m2", lambda v: v < 60, lambda v: v < 60),
    ],
}
PREFIX = {"ecg": "ECG", "clin": "CLIN", "lab": "LAB"}


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def agents_for_row(tools_row, agent_row, kb: list[dict]) -> dict:
    kb_by_name: dict = {}
    for s in kb:
        for n in s["applies_to"]:
            kb_by_name.setdefault(n, []).append(s["id"])
    out = {}
    for mod, spec in SPEC.items():
        ev = []
        for k, (name, label, unit, up, salient) in enumerate(spec, 1):
            v = _num(tools_row.get(f"{mod}__{name}"))
            if v is None:
                continue
            ev.append({"id": f"{PREFIX[mod]}-{k:02d}", "name": name, "label": label, "value": round(v, 3), "unit": unit,
                       "direction": "up" if up(v) else "down", "salient": bool(salient(v)),
                       "kb": kb_by_name.get(name, [])})
        avail = int(agent_row.get(f"avail_{mod}", 0)) == 1
        p, u = _num(agent_row.get(f"p_{mod}")), _num(agent_row.get(f"u_{mod}"))
        out[mod] = {"available": avail, "probability_percent": round(100 * p, 1) if (avail and p is not None) else None,
                    "uncertainty": round(u, 3) if (avail and u is not None) else None, "evidence": ev}
    return out
