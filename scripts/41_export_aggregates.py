#!/usr/bin/env python
"""Step 41 (any server): collect the AGGREGATE results that may leave the server into one zip.

  python scripts/41_export_aggregates.py
  -> results/<run_tag>/export/Sabzevari_results_<YYYYMMDD_HHMM>.zip

Only tables, figures, metrics and run summaries are collected. Every CSV/JSON/TeX file is scanned and refused if it
contains patient-level identifiers (stay_id, subject_id, hadm_id, study_id columns or keys). Patient-level files
(parquet, jsonl, predictions, embeddings, rating sheets) are never included. Check the printed list before you
download the zip; it is the only thing that should go to your laptop (PhysioNet DUA).
"""

import json
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from acsrisk.common import Paths, base_parser, config_from_args, setup_logging  # noqa: E402

ALLOWED_EXT = {".csv", ".tex", ".json", ".pdf", ".png", ".md"}
DENY_NAME = re.compile(r"(patient_level|SERVER_ONLY|KEY_do_not|predictions|embeddings|\.parquet|\.jsonl|\.npz|\.pt$)",
                       re.I)
ID_PATTERN = re.compile(r"\b(stay_id|subject_id|hadm_id|study_id)\b")
PROCESSED_OK = ["cohort_flow.csv", "cohort_summary.json", "ecg_qc_summary.json", "splits_meta.json",
                "agents/ecg_tools_summary.json"]


def has_identifiers(p: Path) -> bool:
    if p.suffix in (".pdf", ".png"):
        return False
    try:
        head = p.read_text(encoding="utf-8", errors="ignore")[:200_000]
    except OSError:
        return True
    if p.suffix == ".csv":
        return bool(ID_PATTERN.search(head.splitlines()[0] if head else ""))
    return bool(ID_PATTERN.search(head))


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("41_export_aggregates", cfg, paths)
    cands: list[tuple[Path, str]] = []
    for p in sorted(paths.results.rglob("*")):
        if not p.is_file() or "export" in p.relative_to(paths.results).parts:
            continue
        rel = p.relative_to(paths.results)
        if p.suffix.lower() not in ALLOWED_EXT or DENY_NAME.search(p.name):
            continue
        if rel.parts[0] == "runs" and p.name not in ("history.csv", "meta.json"):
            continue
        cands.append((p, f"results/{rel.as_posix()}"))
    for name in PROCESSED_OK:
        p = paths.processed / name
        if p.exists():
            cands.append((p, f"processed/{name}"))

    keep, refused = [], []
    for p, arc in cands:
        (refused if has_identifiers(p) else keep).append((p, arc))
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = paths.results / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"Sabzevari_results_{cfg['project']['run_tag']}_{stamp}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p, arc in keep:
            z.write(p, arc)
        z.writestr("MANIFEST.json", json.dumps({"created": stamp, "run_tag": cfg["project"]["run_tag"],
                                                "files": [a for _, a in keep],
                                                "refused_identifiers": [a for _, a in refused]}, indent=2))
    for _, arc in keep:
        log.info("  + %s", arc)
    for _, arc in refused:
        log.warning("  REFUSED (contains identifier columns/keys): %s", arc)
    log.info("%d files exported, %d refused -> %s (%.1f MB)", len(keep), len(refused), zpath,
             zpath.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
