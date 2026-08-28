from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from pathlib import Path


STAGES = ("tokenizer", "train-policy", "decoder-rl", "policy-rl")


def run_directory(config: dict) -> Path:
    map_name = str(config["experiments"][0]["name"])
    start_time = f"{time.time_ns()}:{time.perf_counter_ns()}"
    digest = hashlib.sha256(start_time.encode()).hexdigest()[:10]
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
    checkpoints = list(stage_directory(run_dir, stage).glob(prefix))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint in stage {stage!r}")
    return max(checkpoints, key=lambda path: (path.stat().st_mtime_ns, path.name))


def latest_stage_checkpoint_if_exists(run_dir: Path, stage: str) -> Path | None:
    """Return the latest checkpoint without creating a stage directory."""
    if stage not in STAGES:
        raise ValueError(f"unknown source stage {stage!r}; choose from {STAGES}")
    directory = run_dir / "models" / stage
    prefix = "tokenizer_*.pt" if stage == "tokenizer" else "model_*.pt"
    checkpoints = list(directory.glob(prefix)) if directory.exists() else []
    return (
        max(checkpoints, key=lambda path: (path.stat().st_mtime_ns, path.name))
        if checkpoints else None
    )


def source_checkpoint(run_dir: Path, stage_config: dict) -> tuple[str | None, Path | None]:
    """Resolve the source declared by one training-stage configuration."""
    stage = stage_config.get("source")
    if stage is None:
        return None, None
    stage = str(stage)
    return stage, latest_stage_checkpoint(run_dir, stage)
