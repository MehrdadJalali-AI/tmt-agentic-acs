"""Specialised agents (docs/02 §5): deterministic tools + predictive heads + evidence schema."""

from __future__ import annotations

from pathlib import Path

from acsrisk.common import PACKAGE_ROOT, Paths, base_parser, load_config

AGENTS_YAML = PACKAGE_ROOT / "configs" / "agents.yaml"
MODS = ("ecg", "clin", "lab")


def agent_parser(doc: str):
    return base_parser(doc)


def agent_config(args) -> dict:
    """default.yaml + agents.yaml + any --extra-config + --set."""
    return load_config(args.config, [str(AGENTS_YAML), *args.extra_config], args.sets)


def agent_dir(cfg: dict, paths: Paths) -> Path:
    d = paths.results / cfg["agents"]["out_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def agent_proc(cfg: dict, paths: Paths) -> Path:
    """Processed (patient-level) agent files: data/processed/<run_tag>/<agents.out_dir>/."""
    d = paths.processed / cfg["agents"]["out_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d
