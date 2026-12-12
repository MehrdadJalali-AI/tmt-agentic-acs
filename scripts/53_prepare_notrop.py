#!/usr/bin/env python
"""Step 53 (CPU server): prepare the "no troponin" sensitivity analysis (label circularity, docs/01 §4 A).

Creates data/processed/notrop/ that mirrors data/processed/main/ (symlinks, no copies of ECG shards) except that every
troponin T value is removed from the event files (events_T*.parquet) and the troponin summary features
(labsum_T*.parquet) are set to missing. All other inputs, the cohort, labels and splits are identical.
Afterwards the TMT and the tabular baselines are retrained with --set project.run_tag=notrop (see run_extras2.sh).

  python scripts/53_prepare_notrop.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from acsrisk.common import Paths, base_parser, config_from_args, setup_logging  # noqa: E402

TAG = "notrop"


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("53_prepare_notrop", cfg, paths)
    src = paths.processed
    dst = src.parent / TAG
    if src.name == TAG:
        raise SystemExit("run this with the main run_tag, not notrop")
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.startswith(("agents", "events_", "labsum_")):
            continue
        q = dst / p.name
        if not q.exists() and not q.is_symlink():
            os.symlink(p, q)
    for p in sorted(src.glob("events_*.parquet")):
        ev = pd.read_parquet(p)
        n0 = len(ev)
        ev = ev[ev["item"] != "troponin_t"]
        ev.to_parquet(dst / p.name, index=False)
        log.info("%s: removed %d troponin events of %d", p.name, n0 - len(ev), n0)
    for p in sorted(src.glob("labsum_*.parquet")):
        ls = pd.read_parquet(p)
        for c in ls.columns:
            if c.startswith("trop_"):
                ls[c] = np.nan
        ls.to_parquet(dst / p.name, index=False)
    log.info("prepared %s (troponin removed; everything else symlinked to %s)", dst, src)


if __name__ == "__main__":
    main()
