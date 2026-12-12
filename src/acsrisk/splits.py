"""Patient-level splits with a temporal hold-out (docs/01 §6). No patient appears in two splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ["train", "val", "select", "calib", "test"]
ALL_SPLITS = SPLITS + ["test_temporal"]


def make_splits(cohort: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["splits"]
    groups = cohort.groupby("subject_id")["anchor_year_group"].first()
    hold = s["temporal_holdout_group"]
    if hold not in set(groups.unique()):
        raise ValueError(f"temporal_holdout_group {hold!r} not found. Available groups: "
                         f"{sorted(groups.unique())} -> set splits.temporal_holdout_group in the config")
    subj_label = cohort.groupby("subject_id")["label_acs"].max()
    temporal = groups[groups == hold].index
    rest = subj_label.drop(index=temporal)
    rng = np.random.default_rng(s["seed"])
    fr = s["fractions"]
    names = list(fr)
    cuts = np.cumsum([fr[n] for n in names])
    cuts = cuts / cuts[-1]
    assign = {}
    for _, ids in rest.groupby(rest):                      # stratify by patient-level label
        ids = np.array(sorted(ids.index))
        rng.shuffle(ids)
        bounds = np.round(cuts * len(ids)).astype(int)
        start = 0
        for name, end in zip(names, bounds):
            for sid in ids[start:end]:
                assign[sid] = name
            start = end
    for sid in temporal:
        assign[sid] = "test_temporal"
    return pd.DataFrame({"subject_id": list(assign), "split": list(assign.values())})


def check_no_leakage(splits: pd.DataFrame) -> None:
    dup = splits["subject_id"].duplicated().sum()
    if dup:
        raise AssertionError(f"{dup} subjects appear in more than one split")
