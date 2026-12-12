"""Config loading, output paths, logging, seeding and small IO helpers.

Logging never prints row-level patient data: only counts, schemas and aggregates.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # server_package/


# ----------------------------------------------------------------------------- config
def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_set(cfg: dict, assignment: str) -> None:
    if "=" not in assignment:
        raise ValueError(f"--set expects key.path=value, got {assignment!r}")
    key, raw = assignment.split("=", 1)
    value = yaml.safe_load(raw)
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(config: str | Path | None = None, extra: list[str] | None = None,
                sets: list[str] | None = None) -> dict:
    """Load configs/default.yaml, merge extra YAML files (e.g. smoke.yaml), then --set overrides."""
    base_path = Path(config) if config else PACKAGE_ROOT / "configs" / "default.yaml"
    with open(base_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for path in extra or []:
        with open(path, encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})
    for assignment in sets or []:
        _apply_set(cfg, assignment)
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="base config (default: configs/default.yaml)")
    p.add_argument("--extra-config", action="append", default=[],
                   help="additional YAML merged on top (e.g. configs/smoke.yaml)")
    p.add_argument("--set", action="append", default=[], dest="sets",
                   help="override, e.g. --set train.max_epochs=10")
    return p


def config_from_args(args: argparse.Namespace) -> dict:
    return load_config(args.config, args.extra_config, args.sets)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- paths
class Paths:
    """Resolves every input/output location from the config.

    Raw inputs are read-only. Outputs go only to data/processed, results, logs, checkpoints,
    each under a <run_tag> sub-folder so the smoke test never mixes with the main run.
    """

    def __init__(self, cfg: dict):
        p = cfg["paths"]
        self.root = Path(os.path.expanduser(p["root"])).resolve()
        tag = cfg["project"]["run_tag"]
        self.raw_ecg = self.root / p["raw_ecg"]
        self.raw_hosp = self.root / p["raw_hosp"]
        self.raw_ed = self.root / p["raw_ed"]
        self.processed = self.root / p["processed"] / tag
        self.ecg_shards = self.processed / "ecg_shards"
        self.results = self.root / p["results"] / tag
        self.logs = self.root / p["logs"] / tag
        self.checkpoints = self.root / p["checkpoints"] / tag

    def ensure(self) -> "Paths":
        for d in (self.processed, self.ecg_shards, self.results, self.logs, self.checkpoints):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def hosp(self, table: str) -> Path:
        return self.raw_hosp / f"{table}.csv.gz"

    def ed(self, table: str) -> Path:
        return self.raw_ed / f"{table}.csv.gz"


# ----------------------------------------------------------------------------- logging
def setup_logging(script: str, cfg: dict, paths: Paths) -> logging.Logger:
    """Log to stdout and logs/<run_tag>/<script>_<timestamp>.log; record config + environment."""
    paths.ensure()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = paths.logs / f"{script}_{stamp}.log"
    logger = logging.getLogger(script)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.propagate = False
    logger.info("script=%s run_tag=%s config_hash=%s log=%s", script, cfg["project"]["run_tag"],
                config_hash(cfg), log_file)
    logger.info("host=%s python=%s cwd=%s", platform.node(), sys.version.split()[0], os.getcwd())
    snap = paths.logs / f"{script}_{stamp}_config.yaml"
    with open(snap, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    return logger


class Timer:
    def __init__(self, logger: logging.Logger, what: str):
        self.logger, self.what = logger, what

    def __enter__(self):
        self.t0 = time.time()
        self.logger.info("START %s", self.what)
        return self

    def __exit__(self, *exc):
        self.logger.info("DONE  %s in %.1f min", self.what, (time.time() - self.t0) / 60)


# ----------------------------------------------------------------------------- misc
def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(path: Path, hint: str = "") -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(f"Required input missing: {path}. {hint}")
    return Path(path)
