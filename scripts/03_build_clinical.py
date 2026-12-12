#!/usr/bin/env python
"""Step 03 (CPU server): clinical + laboratory features per prediction horizon -> parquet.

For each horizon T in {T0, T1, T3}:
  static_<T>.parquet   one row per stay: demographics, triage, complaint flags, prior comorbidities,
                       home medications recorded <= T (raw values; normalised later on TRAIN only)
  events_<T>.parquet   long table of lab results (storetime <= T, + 1-year history) and ED vital signs
                       (charttime <= T), capped at labs.max_events most recent per stay
  labsum_<T>.parquet   interpretable troponin features (first/second value, delta, interval, max/ULN)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from acsrisk import features as F  # noqa: E402
from acsrisk.common import Paths, Timer, base_parser, config_from_args, setup_logging  # noqa: E402


def main():
    args = base_parser(__doc__).parse_args()
    cfg = config_from_args(args)
    paths = Paths(cfg).ensure()
    log = setup_logging("03_build_clinical", cfg, paths)
    c = pd.read_parquet(paths.processed / "cohort.parquet")
    labs = pd.read_parquet(paths.processed / "labs_long.parquet")
    log.info("cohort stays=%d, cached lab rows=%d", len(c), len(labs))

    with Timer(log, "triage + prior comorbidities"):
        tri = F.triage_features(c, paths)
        hx = F.prior_comorbidities(c, paths, cfg)
    for h in cfg["cohort"]["horizons"]:
        with Timer(log, f"horizon {h}"):
            meds = F.home_medications(c, paths, cfg, h)
            static = tri.merge(hx, on="stay_id").merge(meds, on="stay_id")
            ev = pd.concat([F.lab_events(c, labs, cfg, h), F.vital_events(c, paths, cfg, h)], ignore_index=True)
            if (ev["dt_hours"] < 0).any():
                raise AssertionError("LEAKAGE: event after prediction time")
            ev = F.cap_events(ev, cfg["labs"]["max_events"])
            labsum = F.troponin_summary(c, ev)
            static.to_parquet(paths.processed / f"static_{h}.parquet", index=False)
            ev.to_parquet(paths.processed / f"events_{h}.parquet", index=False)
            labsum.to_parquet(paths.processed / f"labsum_{h}.parquet", index=False)
        log.info("%s: static features=%d, events=%d (labs=%d, vitals=%d), stays with >=1 troponin=%d",
                 h, static.shape[1] - 1, len(ev), (ev.source == "lab").sum(), (ev.source == "vital").sum(),
                 int((labsum["trop_n"] > 0).sum()))
        miss = static.drop(columns="stay_id").isna().mean().sort_values(ascending=False).head(8)
        log.info("%s: highest missingness %s", h, {k: round(float(v), 3) for k, v in miss.items()})


if __name__ == "__main__":
    main()
