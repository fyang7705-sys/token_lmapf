from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path


STAGES = ("tokenizer", "train-policy", "decoder-rl", "policy-rl")


def run_directory(config: dict) -> Path:
    map_name = str(config["experiments"][0]["name"])
    identity = {
        key: value
        for key, value in config.items()
        if key not in {"source", "run_name", "output_root"}
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()[:10]
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", map_name)
    return Path(config.get("output_root", "runs")) / f"{label}_{digest}"


def stage_directory(run_dir: Path, stage: str) -> Path:
    if stage not in STAGES:
        raise ValueError(f"unknown source stage {stage!r}; choose from {STAGES}")
    directory = run_dir / "models" / stage
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def stage_checkpoint_path(run_dir: Path, stage: str) -> Path:
    prefix = "tokenizer" if stage == "tokenizer" else "model"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = stage_directory(run_dir, stage)
    path = directory / f"{prefix}_{timestamp}.pt"
    index = 2
    while path.exists():
        path = directory / f"{prefix}_{timestamp}_{index}.pt"
        index += 1
    return path


def latest_stage_checkpoint(run_dir: Path, stage: str) -> Path:
    prefix = "tokenizer_*.pt" if stage == "tokenizer" else "model_*.pt"
    checkpoints = sorted(stage_directory(run_dir, stage).glob(prefix))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint in stage {stage!r}")
    return checkpoints[-1]


def source_checkpoint(run_dir: Path, config: dict) -> tuple[str | None, Path | None]:
    stage = config.get("source")
    if stage is None:
        return None, None
    stage = str(stage)
    return stage, latest_stage_checkpoint(run_dir, stage)
