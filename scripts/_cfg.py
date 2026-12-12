#!/usr/bin/env python
"""Helper for the shell runners: prints config-derived values.  python scripts/_cfg.py <key> [--extra-config F] [--set k=v]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acsrisk.common import Paths, load_config  # noqa: E402

key, rest = sys.argv[1], sys.argv[2:]
extra = [rest[i + 1] for i, a in enumerate(rest) if a == "--extra-config"]
sets = [rest[i + 1] for i, a in enumerate(rest) if a == "--set"]
cfg = load_config(None, extra, sets)
p = Paths(cfg)
if key == "logs":
    print(p.logs)
elif key == "tag_dirs":
    print(p.processed, p.results, p.checkpoints, p.logs)
elif key == "train_jobs":
    t = cfg["train"]
    for h in t["horizons"]:
        for s in cfg["project"]["seeds"]:
            for v in t["variants"]:
                print(v, h, s)
    if t["run_ablations"]:
        for v in t["ablations"]:
            for s in t["ablation_seeds"]:
                print(v, t["ablation_horizon"], s)
else:
    raise SystemExit(f"unknown key {key}")
