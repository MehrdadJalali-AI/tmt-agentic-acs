#!/usr/bin/env python
"""Step 02 (CPU server, 32 cores): read WFDB ECGs once -> QC -> filter -> resample -> HDF5 shards.

Default: only the ECGs linked to the cohort (data/processed/<run_tag>/ecg_links.parquet).
--all  : every ECG in record_list.csv (~800k ECGs, ~48 GB of shards). Use this to start while
         MIMIC-IV / MIMIC-IV-ED are still downloading; the later cohort run then finds every
         ECG it needs already in the shards and only rebuilds the index (no re-processing).
Resumable: each shard is written to a temp file and renamed when complete; re-running only
processes ECGs that are not yet in a complete shard.
Outputs: data/processed/<run_tag>/ecg_shards/ecg_XXXX.h5 and data/processed/<run_tag>/ecg_index.parquet
"""

import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk import ecg as E  # noqa: E402
from acsrisk.common import Paths, Timer, base_parser, config_from_args, setup_logging, write_json  # noqa: E402
from acsrisk.mimic import read_machine_measurements, read_record_list  # noqa: E402


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--all", action="store_true", help="preprocess every ECG in record_list.csv")
    args = ap.parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("02_preprocess_ecg", cfg, paths)
    ecfg = cfg["ecg"]

    records = read_record_list(paths)
    path_of = records.drop_duplicates("study_id").set_index("study_id")["path"]
    if args.all:
        wanted = np.unique(records["study_id"].to_numpy())
    else:
        wanted = np.unique(pd.read_parquet(paths.processed / "ecg_links.parquet")["study_id"].to_numpy())
    for tmp in paths.ecg_shards.glob("*.tmp"):
        tmp.unlink()                                   # leftovers of an interrupted run
    done = E.build_index(paths.ecg_shards)
    todo = np.setdiff1d(wanted, done["study_id"].to_numpy())
    S = ecfg["shard_size"]
    existing = [int(p.stem.split("_")[1]) for p in paths.ecg_shards.glob("ecg_*.h5")]
    start = max(existing) + 1 if existing else 0
    n_shards = int(np.ceil(len(todo) / S))
    log.info("ECGs requested=%d already done=%d to process=%d -> %d new shards of <=%d",
             len(wanted), len(wanted) - len(todo), len(todo), n_shards, S)

    with Pool(cfg["compute"]["n_workers"]) as pool:
        for k in range(n_shards):
            ids = todo[k * S:(k + 1) * S]
            sh = start + k
            jobs = [(int(s), paths.raw_ecg / path_of[s], ecfg) for s in ids]
            with Timer(log, f"shard {sh:04d} ({len(ids)} ECGs) {k + 1}/{n_shards}"):
                res = pool.map(E.process_record, jobs, chunksize=32)
                E.write_shard(E.shard_path(paths.ecg_shards, sh), ids, [r[1] for r in res],
                              [r[2] for r in res], ecfg)
            log.info("shard %04d QC: %s", sh, pd.Series([r[2] for r in res]).value_counts().to_dict())

    with Timer(log, "index + machine measurements"):
        idx = E.build_index(paths.ecg_shards)
        idx = idx[idx["study_id"].isin(wanted)]
        mm = read_machine_measurements(paths, ecfg["measurement_missing_sentinel"])
        idx = idx.merge(mm, on="study_id", how="left")
        idx = idx.merge(records[["study_id", "subject_id", "ecg_time"]].drop_duplicates("study_id"),
                        on="study_id", how="left")
        idx.to_parquet(paths.processed / "ecg_index.parquet", index=False)
    qc = {str(k): int(v) for k, v in idx["qc"].value_counts().items()}
    log.info("ECG index: %d ECGs, QC %s", len(idx), qc)
    missing = len(np.setdiff1d(wanted, idx["study_id"].to_numpy()))
    if missing:
        log.error("%d requested ECGs are not in any complete shard — re-run this step", missing)
        sys.exit(1)
    write_json(paths.processed / "ecg_qc_summary.json", {"n": len(idx), "qc": qc})


if __name__ == "__main__":
    main()
