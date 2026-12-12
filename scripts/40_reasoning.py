#!/usr/bin/env python
"""Step 40 (GPU server with a LOCAL LLM): evidence-aware reasoning layer + faithfulness evaluation (E10).

For a sample of stays (stratified by outcome) at the reasoning horizon:
  ours           constrained JSON explanation citing evidence IDs + guideline IDs, verifier, one retry
  unconstrained  free-text explanation from the same bundle, no schema, no knowledge base
  template       deterministic guideline-linked explanation, no LLM
  zero_shot      the LLM estimates the ACS probability itself from the raw tool features
                 (shows why the risk number must come from the prediction pipeline)
The LLM receives the calibrated risk and category; it may not change them.

  python scripts/40_reasoning.py --demo          # synthetic case only (no patient data) -> figure example
  python scripts/40_reasoning.py                 # validation sample (repeatable)
  python scripts/40_reasoning.py --final         # ONE-TIME test sample (lock)
Patient-level outputs (explanations, rating sheet) stay on the server under results/<run_tag>/agents/reasoning/.
Only the aggregate metrics tables may leave the server.
"""

import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk import metrics as M  # noqa: E402
from acsrisk import report as R  # noqa: E402
from acsrisk.agents import agent_config, agent_dir, agent_parser, agent_proc  # noqa: E402
from acsrisk.common import PACKAGE_ROOT, Paths, setup_logging, write_json  # noqa: E402
from acsrisk.reasoning import explain as X  # noqa: E402
from acsrisk.reasoning.evidence import agents_for_row  # noqa: E402
from acsrisk.reasoning.llm import LocalLLM  # noqa: E402

DEMO_TOOLS = {  # SYNTHETIC case for the manuscript figure — not derived from any patient
    "ecg__ste_flag": 0, "ecg__std_flag": 1, "ecg__st_max_elev_mv": 0.04, "ecg__st_max_depr_mv": -0.12,
    "ecg__stmt_lbbb_or_paced": 0, "ecg__mm_hr": 96, "ecg__mm_qtc": 452,
    "clin__age": 67, "clin__sex_male": 1, "clin__cc_chest_pain": 1, "clin__n_risk_factors": 3,
    "clin__known_atherosclerosis": 0, "clin__last_sbp": 142, "clin__last_heartrate": 94, "clin__last_o2sat": 97,
    "lab__trop_n": 2, "lab__trop_first": 0.02, "lab__trop_first_above_uln": 1, "lab__trop_second": 0.09,
    "lab__trop_delta_abs": 0.07, "lab__trop_interval_h": 2.5, "lab__trop_max_over_uln": 9.0, "lab__egfr": 74}
DEMO_AGENTS = {"p_ecg": 0.31, "u_ecg": 0.04, "avail_ecg": 1, "p_clin": 0.18, "u_clin": 0.03, "avail_clin": 1,
               "p_lab": 0.71, "u_lab": 0.05, "avail_lab": 1}


def run_case(llm, b, cfg, tools_row):
    rec = {}
    tol = cfg["reasoning"]["numeric_tolerance"]
    text, dt = llm.chat(X.SYSTEM, X.user_prompt(b), X.SCHEMA)
    out = X.parse_json(text)
    v1 = X.verify(out, b, tol)
    rec["ours_first_pass"], rec["latency_s"] = v1["passed"], dt
    attempts = 0
    while not v1["passed"] and attempts < cfg["reasoning"]["max_retries"]:
        attempts += 1
        text, dt = llm.chat(X.SYSTEM, X.user_prompt(b) + "\nYour previous answer failed verification; follow every rule.",
                            X.SCHEMA)
        out = X.parse_json(text)
        v1 = X.verify(out, b, tol)
    rec.update({f"ours_{k}": v for k, v in v1.items()})
    rec["ours_output"] = out
    ut, _ = llm.chat(X.UNCONSTRAINED_SYSTEM, X.user_prompt(b).split("\n\nReturn JSON")[0])
    rec["unc_hallucinated_findings"] = X.hallucinations(ut, b)
    rec["unc_risk_consistent"] = X.risk_mentions_consistent(ut, b)
    rec["unc_output"] = ut
    tpl = X.template_explanation(b)
    vt = X.verify(tpl, b, tol)
    rec.update({f"template_{k}": v for k, v in vt.items()})
    rec["template_output"] = tpl
    feats = {k: X.fmt_value(v) for k, v in tools_row.items() if X.fmt_value(v) is not None}
    zt, _ = llm.chat(X.ZEROSHOT_SYSTEM, "Patient data at prediction time (JSON):\n" + json.dumps(feats))
    zj = X.parse_json(zt) or {}
    try:
        rec["zero_shot_prob"] = float(zj.get("probability")) / 100.0
    except (TypeError, ValueError):
        rec["zero_shot_prob"] = np.nan
    return rec


def main():
    ap = agent_parser(__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    cfg = agent_config(args)
    rc = cfg["reasoning"]
    paths = Paths(cfg).ensure()
    log = setup_logging("40_reasoning" + ("_final" if args.final else "_demo" if args.demo else ""), cfg, paths)
    base = agent_dir(cfg, paths) / "reasoning"
    base.mkdir(parents=True, exist_ok=True)
    kb = X.load_kb(PACKAGE_ROOT / rc["kb_path"])
    llm = LocalLLM(cfg)
    if not llm.ping():
        log.error("local LLM not reachable at %s — start it first (scripts/39_start_llm.sh)", rc["endpoint"])
        sys.exit(1)

    if args.demo:
        agents = agents_for_row(DEMO_TOOLS, DEMO_AGENTS, kb)
        ev = [e for a in agents.values() for e in a["evidence"]]
        b = X.bundle(0.62, "high", False, agents, X.retrieve(kb, ev, False))
        rec = run_case(llm, b, cfg, DEMO_TOOLS)
        write_json(base / "demo_synthetic_case.json", {"bundle": b, "result": rec})
        log.info("synthetic demo written to %s (verifier passed: %s)", base / "demo_synthetic_case.json", rec["ours_passed"])
        return

    split = "test" if args.final else "val"
    lock = base / "final" / "LOCK"
    if args.final and lock.exists() and not args.force:
        log.error("reasoning final evaluation already done (%s)", lock)
        sys.exit(1)
    h = rc.get("horizon", "T3")
    fused = pd.read_parquet(agent_dir(cfg, paths) / f"fused_{h}.parquet")
    ao = pd.read_parquet(agent_dir(cfg, paths) / f"agent_outputs_{h}.parquet").set_index("stay_id")
    tools = pd.read_parquet(agent_proc(cfg, paths) / f"tools_{h}.parquet").set_index("stay_id")
    pool = fused[fused["split"] == split]
    n = args.n or rc["sample_size"]
    rng = np.random.default_rng(cfg["splits"]["seed"])
    pos = pool[pool.y == 1].sample(min(n // 2, int(pool.y.sum())), random_state=rng.integers(1 << 31))
    neg = pool[pool.y == 0].sample(min(n - len(pos), int((pool.y == 0).sum())), random_state=rng.integers(1 << 31))
    sample = pd.concat([pos, neg]).sample(frac=1, random_state=1)
    log.info("%s: %d cases (%d ACS)", split, len(sample), int(sample.y.sum()))

    recs = []
    t0 = time.time()
    for i, r in enumerate(sample.itertuples(index=False), 1):
        trow = tools.loc[r.stay_id].to_dict()
        agents = agents_for_row(trow, ao.loc[r.stay_id].to_dict(), kb)
        ev = [e for a in agents.values() for e in a["evidence"]]
        b = X.bundle(r.p_fused, r.risk_category, bool(r.deferred), agents, X.retrieve(kb, ev, bool(r.deferred)))
        try:
            rec = run_case(llm, b, cfg, {k: v for k, v in trow.items() if not k.startswith("heart_")})
        except Exception as exc:  # keep going; count failures
            rec = {"error": type(exc).__name__}
        rec.update({"stay_id": int(r.stay_id), "y": int(r.y), "p_fused": float(r.p_fused), "category": r.risk_category})
        recs.append(rec)
        if i % 25 == 0:
            log.info("%d/%d cases (%.1f min)", i, len(sample), (time.time() - t0) / 60)

    out = base / split
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "outputs_patient_level.jsonl", "w", encoding="utf-8") as fh:   # stays on the server
        for rec in recs:
            fh.write(json.dumps(rec, default=str) + "\n")
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.endswith("_output")} for r in recs])
    ok = df[df.get("error").isna()] if "error" in df else df

    def rate(col):
        return float(ok[col].mean()) if col in ok and len(ok) else np.nan

    def claim_prec(prefix):
        nc = ok.get(f"{prefix}_n_claims")
        return float(ok[f"{prefix}_n_claims_grounded"].sum() / max(nc.sum(), 1)) if nc is not None else np.nan

    rows = [
        {"Variant": "Ours (constrained + KB + verifier)", "Schema valid": rate("ours_schema_valid"),
         "Verifier pass (1st attempt)": rate("ours_first_pass"), "Verifier pass (final)": rate("ours_passed"),
         "Claim grounding precision": claim_prec("ours"), "Cases with hallucinated finding": float((ok["ours_n_hallucinated_findings"] > 0).mean()),
         "Risk category consistent": rate("ours_risk_consistent")},
        {"Variant": "Unconstrained LLM explanation", "Schema valid": np.nan, "Verifier pass (1st attempt)": np.nan,
         "Verifier pass (final)": np.nan, "Claim grounding precision": np.nan,
         "Cases with hallucinated finding": float((ok["unc_hallucinated_findings"] > 0).mean()),
         "Risk category consistent": rate("unc_risk_consistent")},
        {"Variant": "Template (no LLM)", "Schema valid": rate("template_schema_valid"),
         "Verifier pass (1st attempt)": rate("template_passed"), "Verifier pass (final)": rate("template_passed"),
         "Claim grounding precision": claim_prec("template"),
         "Cases with hallucinated finding": float((ok["template_n_hallucinated_findings"] > 0).mean()),
         "Risk category consistent": rate("template_risk_consistent")},
    ]
    met = pd.DataFrame(rows)
    zs = ok[np.isfinite(ok["zero_shot_prob"])]
    zrow = {"n": len(zs), "zero_shot_auroc": M.roc_auc_score(zs.y, zs.zero_shot_prob) if zs.y.nunique() == 2 else np.nan,
            "zero_shot_auprc": M.average_precision_score(zs.y, zs.zero_shot_prob) if zs.y.nunique() == 2 else np.nan,
            "pipeline_auroc_same_cases": M.roc_auc_score(zs.y, zs.p_fused) if zs.y.nunique() == 2 else np.nan,
            "pipeline_auprc_same_cases": M.average_precision_score(zs.y, zs.p_fused) if zs.y.nunique() == 2 else np.nan,
            "zero_shot_parse_rate": float(np.isfinite(ok["zero_shot_prob"]).mean()),
            "errors": int(len(df) - len(ok)), "median_latency_s": float(ok["latency_s"].median()),
            "note": "sample is outcome-balanced (50% ACS); AUPRC reflects that prevalence"}
    met.to_csv(out / "faithfulness.csv", index=False)
    pd.DataFrame([zrow]).to_csv(out / "zero_shot_vs_pipeline.csv", index=False)
    R.latex_table(met.assign(**{c: met[c].map(lambda v: R.fmt(v, 3)) for c in met.columns if c != "Variant"}),
                  f"Faithfulness of explanations ({split} sample, n={len(ok)}).", f"tab:faithfulness_{split}",
                  out / "faithfulness.tex")
    # blinded rating sheet for a credentialed clinician (server only); the variant key is kept separately
    sheet, key = [], []
    for rec in recs:
        if "error" in rec:
            continue
        variants = [("ours", json.dumps(rec["ours_output"])), ("unconstrained", rec["unc_output"]),
                    ("template", json.dumps(rec["template_output"]))]
        random.Random(rec["stay_id"]).shuffle(variants)
        for slot, (name, txt) in zip("ABC", variants):
            sheet.append({"case": rec["stay_id"], "slot": slot, "text": txt, "correct_1to5": "", "complete_1to5": "",
                          "useful_1to5": "", "unsafe_statement_yes_no": ""})
            key.append({"case": rec["stay_id"], "slot": slot, "variant": name})
    pd.DataFrame(sheet).to_csv(out / "clinician_rating_sheet_SERVER_ONLY.csv", index=False)
    pd.DataFrame(key).to_csv(out / "clinician_rating_KEY_do_not_share_with_raters.csv", index=False)
    log.info("faithfulness:\n%s", met.to_string(index=False))
    log.info("zero-shot vs pipeline: %s", zrow)
    if args.final:
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(f"reasoning final evaluation at {datetime.now().isoformat()}\n")


if __name__ == "__main__":
    main()
