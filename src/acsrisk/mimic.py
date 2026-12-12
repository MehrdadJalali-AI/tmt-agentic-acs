"""Readers for the raw PhysioNet files (read-only). Large tables are streamed with pyarrow."""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from acsrisk.common import Paths, require

TIME = "datetime64[ns]"
warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")


def read_csv(path: Path, usecols: list[str] | None = None, parse_dates: list[str] | None = None,
             dtype: dict | None = None) -> pd.DataFrame:
    require(path)
    df = pd.read_csv(path, usecols=usecols, dtype=dtype, low_memory=False)
    for col in parse_dates or []:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def norm_icd(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(".", "", regex=False).str.strip().str.upper()


def code_matches(codes: pd.Series, versions: pd.Series, icd10_prefixes=(), icd9_prefixes=(),
                 icd10_exact=(), icd9_exact=()) -> pd.Series:
    """Boolean mask: ICD-10 / ICD-9 prefix or exact match (codes already normalised)."""
    v10 = versions.astype(int) == 10
    v9 = versions.astype(int) == 9
    m = pd.Series(False, index=codes.index)
    if icd10_prefixes:
        m |= v10 & codes.str.startswith(tuple(icd10_prefixes))
    if icd10_exact:
        m |= v10 & codes.isin(list(icd10_exact))
    if icd9_prefixes:
        m |= v9 & codes.str.startswith(tuple(icd9_prefixes))
    if icd9_exact:
        m |= v9 & codes.isin(list(icd9_exact))
    return m


# ----------------------------------------------------------------------------- ECG metadata
def read_record_list(paths: Paths) -> pd.DataFrame:
    df = read_csv(require(paths.raw_ecg / "record_list.csv"),
                  usecols=["subject_id", "study_id", "ecg_time", "path"], parse_dates=["ecg_time"])
    return df


def read_machine_measurements(paths: Paths, sentinel: float) -> pd.DataFrame:
    """Derived interval/axis features per ECG (ms, degrees). Sentinel values -> NaN."""
    cols = ["study_id", "rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end", "t_end",
            "p_axis", "qrs_axis", "t_axis"]
    mm = read_csv(require(paths.raw_ecg / "machine_measurements.csv"), usecols=cols)
    num = mm[cols[1:]].apply(pd.to_numeric, errors="coerce")
    num = num.mask(num.abs() >= sentinel)
    out = pd.DataFrame({"study_id": mm["study_id"]})
    rr = num["rr_interval"].where(num["rr_interval"] > 0)
    out["mm_hr"] = 60000.0 / rr
    out["mm_pr"] = num["qrs_onset"] - num["p_onset"]
    out["mm_qrs"] = num["qrs_end"] - num["qrs_onset"]
    out["mm_qt"] = num["t_end"] - num["qrs_onset"]
    out["mm_qtc"] = out["mm_qt"] / np.sqrt(rr / 1000.0)
    for a in ("p_axis", "qrs_axis", "t_axis"):
        out[f"mm_{a}"] = num[a]
    for c in out.columns[1:]:
        out[c] = out[c].where(np.isfinite(out[c]))
    return out.drop_duplicates("study_id")


MM_COLS = ["mm_hr", "mm_pr", "mm_qrs", "mm_qt", "mm_qtc", "mm_p_axis", "mm_qrs_axis", "mm_t_axis"]


# ----------------------------------------------------------------------------- labevents (large)
def stream_labevents(paths: Paths, itemids: list[int], subject_ids: np.ndarray | None,
                     logger: logging.Logger, block_mb: int = 64) -> pd.DataFrame:
    """Single streaming pass over hosp/labevents.csv.gz keeping only the configured items/subjects."""
    path = require(paths.hosp("labevents"))
    cols = ["subject_id", "itemid", "charttime", "storetime", "valuenum", "ref_range_upper"]
    convert = pacsv.ConvertOptions(
        include_columns=cols,
        column_types={"subject_id": pa.int64(), "itemid": pa.int64(), "charttime": pa.timestamp("s"),
                      "storetime": pa.timestamp("s"), "valuenum": pa.float64(),
                      "ref_range_upper": pa.float64()},
        strings_can_be_null=True)
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=block_mb << 20),
                            convert_options=convert)
    items = pa.array(itemids, pa.int64())
    subjects = pa.array(np.asarray(subject_ids, dtype=np.int64)) if subject_ids is not None else None
    kept, n_in = [], 0
    for batch in reader:
        n_in += batch.num_rows
        mask = pc.is_in(batch.column("itemid"), value_set=items)
        if subjects is not None:
            mask = pc.and_(mask, pc.is_in(batch.column("subject_id"), value_set=subjects))
        sub = batch.filter(mask)
        if sub.num_rows:
            kept.append(sub)
        if n_in % 20_000_000 < batch.num_rows:
            logger.info("labevents scanned rows=%d kept=%d", n_in, sum(b.num_rows for b in kept))
    table = pa.Table.from_batches(kept) if kept else pa.table({c: [] for c in cols})
    df = table.to_pandas()
    logger.info("labevents done: scanned=%d kept=%d", n_in, len(df))
    for c in ("charttime", "storetime"):
        df[c] = pd.to_datetime(df[c])
    return df


def compile_regex(pattern: str) -> re.Pattern:
    return re.compile(pattern, flags=re.IGNORECASE)
