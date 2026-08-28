from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import yaml

from .pogema.evaluation import run_online_evaluation
from .models.tokenizer_models import load_tokenizer
from .app.run_layout import (
    run_directory, source_checkpoint, stage_checkpoint_path,
)
from .app.reporting import compact_decoder_rl_summary, compact_training_summary
from .training.runtime import cuda_driver_available, resolve_device
from .core.parallel import _pipeline_worker_count, create_process_pool, warm_process_pool


TOKENIZER_METHOD = "event_prefix"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def snapshot(config_path: Path, config: dict, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / "config.yaml"
    if config_path.resolve() != destination.resolve():
        shutil.copy2(config_path, destination)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unknown", True
    manifest = {
        "git_revision": revision,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "config": config,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def generate(config: dict, run_dir: Path) -> dict:
    map_types = set(config["data"].get("map_types", ()))
    if map_types != {"pogema"}:
        raise ValueError("expert collection is POGEMA/RHCR-only; set data.map_types to [pogema]")
    from .pogema.pogema_data import generate_pogema_dataset

    return generate_pogema_dataset(config, Path(config.get("data_dir", "data")))


def train_tokenizers(
    config: dict, run_dir: Path, device: torch.device, source: Path | None,
) -> tuple[Path, dict]:
    from .training.tokenizer_training import train_tokenizer
    output = stage_checkpoint_path(run_dir, "tokenizer")
    _, result = train_tokenizer(
        Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD,
        config["data"], config["tokenizer"], device, int(config["seed"]),
        init_from=source, output_path=output,
    )
    return output, result


def train_policy(
    config: dict, run_dir: Path, device: torch.device, source: Path, resume_from: Path | None = None,
) -> tuple[Path, dict]:
    if resume_from is None:
        tokenizer = load_tokenizer(str(source), "cpu")
    else:
        from .models.policy_models import load_policy_rl_checkpoint
        _, tokenizer = load_policy_rl_checkpoint(str(resume_from), "cpu")
        assert tokenizer is not None
    from .training.policy_training import train_policy
    output = stage_checkpoint_path(run_dir, "train-policy")
    _, result = train_policy(
        tokenizer, Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD,
        config["data"], config["policy"], config["policy_rl"], device,
        int(config["seed"]), source_method="event", init_from=resume_from,
        output_path=output,
    )
    return output, result


def _run_pipeline(
    args: argparse.Namespace,
    config: dict,
    commands: list[str],
    shared_pool: ProcessPoolExecutor | None,
) -> None:
    run_dir = args.run_dir if args.run_dir is not None else run_directory(config)
    snapshot(args.config, config, run_dir)
    device = resolve_device(config.get("device", "auto"))

    current_stage: str | None = None
    current_checkpoint: Path | None = None
    for command in commands:
        if command == "generate":
            print(json.dumps({"stage": "generate", "data": generate(config, run_dir)}, indent=2))
        if command == "train-tokenizer":
            if current_checkpoint is None:
                current_stage, current_checkpoint = source_checkpoint(run_dir, config["tokenizer"])
            if current_stage not in {None, "tokenizer"}:
                raise ValueError("train-tokenizer source must be null or tokenizer")
            checkpoint, result = train_tokenizers(
                config, run_dir, device, current_checkpoint,
            )
            current_stage, current_checkpoint = "tokenizer", checkpoint
            print(json.dumps({"stage": "tokenizer", "checkpoint": str(checkpoint), **compact_training_summary(result)}, indent=2))
        if command == "train-policy":
            resume_from = None
            if current_checkpoint is None:
                current_stage, current_checkpoint = source_checkpoint(run_dir, config["policy"])
                resume_from = current_checkpoint if current_stage == "train-policy" else None
            if current_stage not in {"tokenizer", "train-policy"} or current_checkpoint is None:
                raise ValueError("train-policy source must be tokenizer or train-policy")
            train_policy_kwargs = (
                {"resume_from": resume_from} if resume_from is not None else {}
            )
            checkpoint, result = train_policy(
                config, run_dir, device, current_checkpoint, **train_policy_kwargs,
            )
            current_stage, current_checkpoint = "train-policy", checkpoint
            print(json.dumps({"stage": "train-policy", "checkpoint": str(checkpoint), **compact_training_summary(result)}, indent=2))
        if command == "decoder-rl":
            from .rl.decoder import run_decoder_rl_stage

            if current_checkpoint is None:
                current_stage, current_checkpoint = source_checkpoint(run_dir, config["decoder_rl"])
            if current_stage not in {"train-policy", "decoder-rl"} or current_checkpoint is None:
                raise ValueError("decoder-rl source must be train-policy or decoder-rl")
            output = stage_checkpoint_path(run_dir, "decoder-rl")
            decoder_kwargs = {"pool": shared_pool} if shared_pool is not None else {}
            checkpoint, result = run_decoder_rl_stage(
                current_checkpoint, output, run_dir, config, device, int(config["seed"]),
                **decoder_kwargs,
            )
            current_stage, current_checkpoint = "decoder-rl", checkpoint
            print(json.dumps({"stage": "decoder-rl", "checkpoint": str(checkpoint), **compact_decoder_rl_summary(result)}, indent=2))
        if command == "policy-rl":
            from .rl.policy import train_policy_rl

            if current_checkpoint is None:
                current_stage, current_checkpoint = source_checkpoint(run_dir, config["policy_rl"])
            if current_stage not in {"train-policy", "decoder-rl", "policy-rl"} or current_checkpoint is None:
                raise ValueError("policy-rl source must be train-policy, decoder-rl, or policy-rl")
            output = stage_checkpoint_path(run_dir, "policy-rl")
            policy_kwargs = {"pool": shared_pool} if shared_pool is not None else {}
            checkpoint, result = train_policy_rl(
                config, run_dir, current_checkpoint,
                output, device, int(config["seed"]), **policy_kwargs,
            )
            current_stage, current_checkpoint = "policy-rl", checkpoint
            print(json.dumps({
                "stage": "policy-rl", "checkpoint": str(checkpoint),
                "iterations": result["completed_iterations"],
                "best_validation_individual_discounted_return": result[
                    "best_validation_individual_discounted_return"
                ],
            }, indent=2))
        if command == "evaluate":
            if current_checkpoint is not None:
                if current_stage not in {"train-policy", "decoder-rl", "policy-rl"}:
                    raise ValueError("evaluate source must be train-policy, decoder-rl, or policy-rl")
                config["evaluation"]["system_path"] = str(current_checkpoint.relative_to(run_dir))
            elif not str(config["evaluation"].get("system_path", "")).strip():
                raise ValueError(
                    "standalone evaluate requires evaluation.system_path in the configuration"
                )
            evaluation_kwargs = {"pool": shared_pool} if shared_pool is not None else {}
            online = run_online_evaluation(
                run_dir, config, device, **evaluation_kwargs,
            )
            print(json.dumps({"stage": "evaluate", "online": online}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Token-LMAPF reproducible pipeline")
    parser.add_argument(
        "command",
        nargs="+",
        help="One or more pipeline steps to run in order, space- or comma-separated: "
        "generate, train-tokenizer, train-policy, decoder-rl, policy-rl, evaluate",
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.config)

    valid_commands = {"generate", "train-tokenizer", "train-policy", "decoder-rl", "policy-rl", "evaluate"}
    commands: list[str] = []
    for token in args.command:
        for part in token.split(","):
            part = part.strip()
            if part:
                if part not in valid_commands:
                    parser.error(f"unknown command {part!r}; choose from {sorted(valid_commands)}")
                commands.append(part)

    produced_stages: set[str] = set()
    required_upstream = {
        "train-policy": {"tokenizer"},
        "decoder-rl": {"train-policy"},
        "policy-rl": {"train-policy", "decoder-rl"},
    }
    command_stage = {
        "train-tokenizer": "tokenizer",
        "train-policy": "train-policy",
        "decoder-rl": "decoder-rl",
        "policy-rl": "policy-rl",
    }
    for command in commands:
        if command in required_upstream and not (required_upstream[command] & produced_stages):
            if args.run_dir is None:
                parser.error(
                    f"{command} requires --run-dir when invoked without its upstream stage in the same command"
                )
        if command in command_stage:
            produced_stages.add(command_stage[command])

    worker_count = _pipeline_worker_count(config, commands)
    shared_pool = None
    try:
        if worker_count:
            shared_pool = create_process_pool(worker_count)
            warm_process_pool(shared_pool, worker_count)
        _run_pipeline(args, config, commands, shared_pool)
    finally:
        if shared_pool is not None:
            shared_pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
