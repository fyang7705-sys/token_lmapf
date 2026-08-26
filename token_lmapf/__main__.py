from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import yaml

from .pogema.evaluation import run_online_evaluation
from .models.dynamic_models import load_dynamic_tokenizer
from .app.run_layout import (
    run_directory, source_checkpoint, stage_checkpoint_path,
)
from .training.training import resolve_device


TOKENIZER_METHOD = "event"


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
    from .training.dynamic_training import train_dynamic_tokenizer
    with tempfile.TemporaryDirectory(prefix="token_lmapf_tokenizer_") as temporary:
        checkpoint, result = train_dynamic_tokenizer(
            Path(config.get("data_dir", "data")), Path(temporary), TOKENIZER_METHOD,
            config["data"], config["tokenizer"], device, int(config["seed"]),
            init_from=source,
        )
        output = stage_checkpoint_path(run_dir, "tokenizer")
        shutil.copy2(checkpoint, output)
    return output, result


def train_policy(
    config: dict, run_dir: Path, device: torch.device, source: Path, resume_from: Path | None = None,
) -> tuple[Path, dict]:
    if resume_from is None:
        tokenizer = load_dynamic_tokenizer(str(source), device)
    else:
        from .models.dynamic_models import load_policy_rl_checkpoint
        _, tokenizer = load_policy_rl_checkpoint(str(resume_from), device)
        assert tokenizer is not None
    from .training.dynamic_training import train_dynamic_policy
    with tempfile.TemporaryDirectory(prefix="token_lmapf_train_policy_") as temporary:
        policy_checkpoint, result = train_dynamic_policy(
            tokenizer, Path(config.get("data_dir", "data")), Path(temporary), TOKENIZER_METHOD,
            config["data"], config["policy"], config["policy_rl"], device,
            int(config["seed"]), source_method="event", init_from=resume_from,
        )
        output = stage_checkpoint_path(run_dir, "train-policy")
        shutil.copy2(policy_checkpoint, output)
    return output, result


def _compact_training_summary(result: dict) -> dict:
    test = result.get("test", {}) if isinstance(result, dict) else {}
    return {
        key: test[key]
        for key in (
            "selection_loss", "latent_mse", "latent_cosine", "latent_norm",
            "action_accuracy", "exact_segment_accuracy",
            "first_action_accuracy", "endpoint_accuracy",
            "stop_bce", "stop_f1", "stop_balanced_accuracy",
            "predicted_mean_duration", "expert_mean_duration",
        )
        if key in test
    }


def _compact_decoder_rl_summary(result: dict) -> dict:
    keys = (
        "decoder_loss",
        "decoder_reward_score", "decoder_goal_completion_rate",
        "decoder_progress_reward", "decoder_invalid_static_rate",
        "decoder_dynamic_block_rate", "decoder_epochs",
        "decoder_tick_progress_reward", "decoder_latent_consistency_mse",
        "decoder_segments", "decoder_ppo_approx_kl",
        "decoder_ppo_clip_fraction", "decoder_ppo_updates",
        "decoder_mappo_actor_loss", "decoder_mappo_central_value_loss",
        "decoder_mappo_entropy",
        "policy_tokens", "policy_mean_duration",
    )
    return {key: result[key] for key in keys if key in result}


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
            print(json.dumps({"stage": "tokenizer", "checkpoint": str(checkpoint), **_compact_training_summary(result)}, indent=2))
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
            print(json.dumps({"stage": "train-policy", "checkpoint": str(checkpoint), **_compact_training_summary(result)}, indent=2))
        if command == "decoder-rl":
            from .rl.decoder import run_decoder_rl_stage

            if current_checkpoint is None:
                current_stage, current_checkpoint = source_checkpoint(run_dir, config["decoder_rl"])
            if current_stage not in {"train-policy", "decoder-rl"} or current_checkpoint is None:
                raise ValueError("decoder-rl source must be train-policy or decoder-rl")
            output = stage_checkpoint_path(run_dir, "decoder-rl")
            checkpoint, result = run_decoder_rl_stage(
                current_checkpoint, output, run_dir, config, device, int(config["seed"]),
            )
            current_stage, current_checkpoint = "decoder-rl", checkpoint
            print(json.dumps({"stage": "decoder-rl", "checkpoint": str(checkpoint), **_compact_decoder_rl_summary(result)}, indent=2))
        if command == "policy-rl":
            from .rl.policy import train_policy_rl

            if current_checkpoint is None:
                current_stage, current_checkpoint = source_checkpoint(run_dir, config["policy_rl"])
            if current_stage not in {"train-policy", "decoder-rl", "policy-rl"} or current_checkpoint is None:
                raise ValueError("policy-rl source must be train-policy, decoder-rl, or policy-rl")
            output = stage_checkpoint_path(run_dir, "policy-rl")
            checkpoint, result = train_policy_rl(
                config, run_dir, current_checkpoint,
                output, device, int(config["seed"]),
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
            online = run_online_evaluation(run_dir, config, device)
            print(json.dumps({"stage": "evaluate", "online": online}, indent=2))


if __name__ == "__main__":
    main()
