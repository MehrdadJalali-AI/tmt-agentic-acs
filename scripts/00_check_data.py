#!/usr/bin/env python
"""Step 00 (CPU server): verify that all raw files exist and match PhysioNet's SHA256SUMS.

Modes
  default        presence of every required table + SHA256 of the small top-level files
  --ecg-files    also check that every .hea/.dat listed in record_list.csv exists (stat only)
  --full-sha     hash EVERY ECG waveform file against SHA256SUMS.txt (≈100 GB read; 1–3 h)
  --require ecg  exit 0 when only the (open) ECG module is complete (credentialed data may arrive later)
Also prints which lab itemids/labels match the config (from d_labitems) so they can be verified.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from acsrisk.common import Paths, Timer, base_parser, config_from_args, setup_logging, sha256_file, write_json  # noqa: E402

HOSP_TABLES = ["patients", "admissions", "diagnoses_icd", "procedures_icd", "labevents", "d_labitems"]
ED_TABLES = ["edstays", "triage", "vitalsign", "diagnosis", "medrecon"]
ECG_FILES = ["record_list.csv", "machine_measurements.csv", "SHA256SUMS.txt"]


def read_sums(path: Path) -> dict:
    sums = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            sums[parts[1].lstrip("*")] = parts[0]
    return sums


def find_sums(raw: Path) -> Path | None:
    for cand in (raw / "SHA256SUMS.txt", raw.parent / "SHA256SUMS.txt"):
        if cand.exists():
            return cand
    return None


def _hash_one(args):
    path, expected = args
    if not path.exists():
        return str(path), "missing"
    return str(path), "ok" if sha256_file(path) == expected else "mismatch"


def verify_sums(sums_file: Path, only: set | None, workers: int, logger):
    base = sums_file.parent
    sums = read_sums(sums_file)
    jobs = [(base / rel, h) for rel, h in sums.items() if only is None or rel in only]
    bad = []
    with Pool(workers) as pool:
        for i, (p, status) in enumerate(pool.imap_unordered(_hash_one, jobs, chunksize=64), 1):
            if status != "ok":
                bad.append((p, status))
            if i % 50000 == 0:
                logger.info("hashed %d/%d files, problems=%d", i, len(jobs), len(bad))
    return len(jobs), bad


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--ecg-files", action="store_true")
    ap.add_argument("--full-sha", action="store_true")
    ap.add_argument("--require", choices=["all", "ecg"], default="all")
    args = ap.parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("00_check_data", cfg, paths)
    report, ok = {}, {"ecg": True, "hosp": True, "ed": True}

    for name, raw, files in (("ecg", paths.raw_ecg, ECG_FILES),
                             ("hosp", paths.raw_hosp, [f"{t}.csv.gz" for t in HOSP_TABLES]),
                             ("ed", paths.raw_ed, [f"{t}.csv.gz" for t in ED_TABLES])):
        missing = [f for f in files if not (raw / f).exists()]
        report[name] = {"dir": str(raw), "missing": missing}
        if missing:
            ok[name] = False
            log.warning("%s: %d/%d required files missing in %s: %s", name, len(missing), len(files), raw, missing)
            hits = sorted(str(p) for p in paths.root.glob(f"data/raw/**/{files[0]}"))[:5]
            if hits:
                log.warning("  found %s elsewhere: %s -> fix paths.raw_%s in configs/default.yaml",
                            files[0], hits, name)
            continue
        sums = find_sums(raw)
        if sums is None:
            log.warning("%s: SHA256SUMS.txt not found next to %s", name, raw)
            continue
        rel = {str((raw / f).relative_to(sums.parent)) for f in files if f != "SHA256SUMS.txt"}
        with Timer(log, f"{name}: SHA256 of {len(rel)} table files"):
            n, bad = verify_sums(sums, rel, cfg["compute"]["n_workers"], log)
        report[name]["sha_checked"], report[name]["sha_problems"] = n, bad
        if bad:
            ok[name] = False
            log.error("%s: checksum problems: %s", name, bad[:10])
        else:
            log.info("%s: %d table files present and checksums OK", name, n)

    if ok["ecg"]:
        rec = pd.read_csv(paths.raw_ecg / "record_list.csv", usecols=["path"])
        log.info("ecg: record_list has %d records", len(rec))
        if args.ecg_files:
            files = [paths.raw_ecg / f"{p}{ext}" for p in rec["path"] for ext in (".hea", ".dat")]
            with Timer(log, f"ecg: stat {len(files)} waveform files"), ThreadPoolExecutor(64) as ex:
                exists = list(ex.map(lambda f: f.exists(), files, chunksize=2000))
            n_missing = len(exists) - sum(exists)
            report["ecg"]["waveform_files_missing"] = n_missing
            if n_missing:
                ok["ecg"] = False
                log.error("ecg: %d waveform files missing (download incomplete?)", n_missing)
            else:
                log.info("ecg: all %d waveform files present", len(files))
        if args.full_sha:
            sums = find_sums(paths.raw_ecg)
            with Timer(log, "ecg: full SHA256 of all waveform files"):
                n, bad = verify_sums(sums, None, cfg["compute"]["n_workers"], log)
            report["ecg"]["full_sha_checked"], report["ecg"]["full_sha_problems"] = n, len(bad)
            if bad:
                ok["ecg"] = False
                log.error("ecg: %d files failed the checksum, e.g. %s", len(bad), bad[:5])

    if ok["hosp"]:
        d = pd.read_csv(paths.hosp("d_labitems"))
        ids = {i: n for n, lst in cfg["labs"]["items"].items() for i in lst}
        sel = d[d["itemid"].isin(ids)]
        for _, r in sel.iterrows():
            log.info("lab item VERIFY: config=%s itemid=%s label=%s fluid=%s", ids[r["itemid"]], r["itemid"],
                     r["label"], r.get("fluid"))
        trop = d[d["label"].str.contains("troponin", case=False, na=False)]
        log.info("all troponin items in d_labitems: %s", trop[["itemid", "label"]].to_dict("records"))
        report["lab_items_found"] = sel[["itemid", "label"]].to_dict("records")

    report["status"] = ok
    write_json(paths.results / "data_check.json", report)
    needed = ["ecg"] if args.require == "ecg" else ["ecg", "hosp", "ed"]
    passed = all(ok[k] for k in needed)
    log.info("DATA CHECK %s (required: %s) -> %s", "PASSED" if passed else "FAILED", needed,
             paths.results / "data_check.json")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
