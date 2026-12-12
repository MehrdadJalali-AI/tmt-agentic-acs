"""Evidence bundles, prompts, output schema, verifier and the template (no-LLM) comparator."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["risk_category", "summary", "claims", "recommended_next_step", "uncertainty_note"],
    "properties": {
        "risk_category": {"type": "string", "enum": ["low", "intermediate", "high", "deferred"]},
        "summary": {"type": "string"},
        "claims": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
            "type": "object", "additionalProperties": False, "required": ["text", "evidence_ids", "kb_ids"],
            "properties": {"text": {"type": "string"},
                           "evidence_ids": {"type": "array", "items": {"type": "string"}},
                           "kb_ids": {"type": "array", "items": {"type": "string"}}}}},
        "recommended_next_step": {"type": "string"},
        "uncertainty_note": {"type": "string"},
    },
}

SYSTEM = (
    "You are a clinical decision-support explainer for suspected acute coronary syndrome in the emergency "
    "department. You receive (1) a calibrated ACS risk and risk category computed by a validated prediction "
    "model, (2) evidence items produced by three specialised agents (ECG, clinical, laboratory), each with an ID, "
    "and (3) guideline statements, each with an ID. Rules: never change the risk value or the risk category; "
    "use only the evidence and statements given; every claim must cite at least one evidence ID; quote numbers "
    "exactly as given; do not mention findings that are not in the evidence; if the case is deferred, say that "
    "the model is uncertain and that repeat testing and clinician review are needed. Answer only with JSON "
    "matching the schema.")

UNCONSTRAINED_SYSTEM = ("You are a clinical decision-support assistant. Explain briefly to an emergency physician "
                        "why this patient has the given ACS risk.")

ZEROSHOT_SYSTEM = ("You are an emergency physician. Estimate the probability (0-100) that this patient has an "
                   "acute coronary syndrome during this visit. Answer only with JSON {\"probability\": <number>}.")

UP = re.compile(r"\b(rise|rising|increas\w*|elevat\w*|high|raised|above)\b", re.I)
DOWN = re.compile(r"\b(fall|falling|decreas\w*|low|normal|below|negative|within)\b", re.I)
NUM = re.compile(r"(?<![A-Za-z0-9-])(-?\d+(?:\.\d+)?)")
FINDINGS = {  # lexicon for hallucination check: phrase -> evidence names that license it
    r"st[- ]?(segment )?elevation|\bste\b|stemi": ["ste_flag", "st_max_elev_mv"],
    r"st[- ]?(segment )?depression": ["std_flag", "st_max_depr_mv"],
    r"bundle branch block|lbbb|paced|pacemaker": ["stmt_lbbb_or_paced"],
    r"troponin": ["trop_first", "trop_max_over_uln", "trop_delta_abs", "trop_n", "trop_first_above_uln"],
    r"tachycard": ["tachycardia", "last_heartrate"],
    r"hypotens|shock": ["hypotension", "last_sbp"],
    r"hypox|oxygen saturation": ["hypoxia", "last_o2sat"],
    r"kidney|renal|egfr|ckd": ["egfr"],
    r"diabet|hypertens|smok|dyslip|risk factor": ["n_risk_factors"],
    r"coronary artery disease|prior (mi|myocardial)|known cad|stent|bypass": ["known_atherosclerosis"],
}


def load_kb(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieve(kb: list[dict], evidence: list[dict], deferred: bool) -> list[dict]:
    names = {e["name"] for e in evidence} | ({"deferral"} if deferred else set())
    return [s for s in kb if names & set(s["applies_to"])]


def bundle(risk: float, category: str, deferred: bool, agents: dict, kb_items: list[dict]) -> dict:
    return {"risk_percent": round(100 * risk, 1), "risk_category": category, "deferred": bool(deferred),
            "agents": agents,
            "guideline_statements": [{"id": s["id"], "statement": s["statement"]} for s in kb_items]}


def user_prompt(b: dict) -> str:
    return ("Case data (JSON):\n" + json.dumps(b, indent=1) +
            "\n\nReturn JSON with keys risk_category, summary, claims[{text, evidence_ids, kb_ids}], "
            "recommended_next_step, uncertainty_note.")


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _numbers(text: str) -> list[float]:
    return [float(x) for x in NUM.findall(text)]


def verify(out: dict | None, b: dict, tol: float) -> dict:
    """Rule-based checks (docs/02 §7). Returns case-level booleans and claim-level counts."""
    res = {"schema_valid": False, "ids_exist": False, "numbers_match": False, "direction_ok": False,
           "risk_consistent": False, "all_claims_cited": False, "n_claims": 0, "n_claims_grounded": 0,
           "n_hallucinated_findings": 0, "passed": False}
    if not isinstance(out, dict) or any(k not in out for k in SCHEMA["required"]) or not isinstance(out.get("claims"), list):
        return res
    res["schema_valid"] = True
    ev = {e["id"]: e for a in b["agents"].values() for e in a["evidence"]}
    kb_ids = {s["id"] for s in b["guideline_statements"]}
    claims = [c for c in out["claims"] if isinstance(c, dict)]
    res["n_claims"] = len(claims)
    allowed = {float(b["risk_percent"])} | {float(a["probability_percent"]) for a in b["agents"].values()
                                            if a.get("probability_percent") is not None}
    ids_ok = cited_ok = num_ok = dir_ok = True
    for c in claims:
        e_ids = [i for i in (c.get("evidence_ids") or []) if isinstance(i, str)]
        k_ids = [i for i in (c.get("kb_ids") or []) if isinstance(i, str)]
        c_cited = bool(e_ids)
        c_ids = all(i in ev for i in e_ids) and all(i in kb_ids for i in k_ids)
        vals = [float(ev[i]["value"]) for i in e_ids if i in ev and isinstance(ev[i]["value"], (int, float, np.number))
                and not isinstance(ev[i]["value"], bool)]
        num_text = c.get("text", "")
        for i in e_ids:                      # numbers inside a cited label or unit ("CKD-EPI 2021", "1.73 m2") are not claims
            if i in ev:
                for frag in (ev[i].get("label") or "", ev[i].get("unit") or ""):
                    if frag:
                        num_text = num_text.replace(frag, " ")
        c_num = True
        for x in _numbers(num_text):
            ok = any(abs(x - v) <= tol * max(abs(v), 1e-6) or round(v, 1) == x or round(v, 2) == x for v in vals)
            if not ok and x not in allowed and not (x.is_integer() and 0 < x <= 12):   # lead numbers, small counts
                c_num = False
        text = num_text                      # direction words inside the cited label ("ST elevation ...") are not claims
        dirs = {ev[i]["direction"] for i in e_ids if i in ev}
        c_dir = not ((dirs == {"down"} and UP.search(text) and not DOWN.search(text)) or
                     (dirs == {"up"} and DOWN.search(text) and not UP.search(text)))
        cited_ok &= c_cited
        ids_ok &= c_ids
        num_ok &= c_num
        dir_ok &= c_dir
        res["n_claims_grounded"] += int(c_cited and c_ids and c_num and c_dir)
    res.update(ids_exist=ids_ok, all_claims_cited=cited_ok and bool(claims), numbers_match=num_ok, direction_ok=dir_ok,
               risk_consistent=out.get("risk_category") == b["risk_category"])
    res["n_hallucinated_findings"] = hallucinations(json.dumps(out), b)
    res["passed"] = all(res[k] for k in ("schema_valid", "ids_exist", "numbers_match", "direction_ok",
                                          "risk_consistent", "all_claims_cited"))
    return res


def hallucinations(text: str, b: dict) -> int:
    present = {e["name"] for a in b["agents"].values() for e in a["evidence"]}
    n = 0
    for rx, names in FINDINGS.items():
        if re.search(rx, text, re.I) and not (present & set(names)):
            n += 1
    return n


def risk_mentions_consistent(text: str, b: dict) -> bool:
    """For free-text comparators: does the text state a risk category that contradicts the model's?"""
    cats = {c for c in ("low", "intermediate", "high") if re.search(rf"\b{c}\b[- ]risk", text, re.I)}
    return not cats or b["risk_category"] in cats


def template_explanation(b: dict) -> dict:
    """Deterministic, guideline-linked explanation without an LLM (comparator)."""
    claims = []
    for agent in b["agents"].values():
        for e in agent["evidence"]:
            if e.get("salient"):
                claims.append({"text": f"{e['label']}: {e['value']} {e.get('unit', '')}".strip(),
                               "evidence_ids": [e["id"]], "kb_ids": e.get("kb", [])})
    if not claims:
        e = next(iter(next(iter(b["agents"].values()))["evidence"]), None)
        if e:
            claims.append({"text": f"{e['label']}: {e['value']}", "evidence_ids": [e["id"]], "kb_ids": []})
    return {"risk_category": b["risk_category"],
            "summary": f"Model-estimated ACS risk {b['risk_percent']}% ({b['risk_category']}).",
            "claims": claims[:8],
            "recommended_next_step": "Repeat troponin/ECG and clinician review." if b["deferred"] else
            "Follow local chest-pain pathway for this risk category.",
            "uncertainty_note": "Model uncertainty above deferral threshold." if b["deferred"] else ""}


def fmt_value(v):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, np.integer):
        return int(v)
    return round(float(v), 3) if isinstance(v, (float, np.floating)) else v
