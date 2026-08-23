from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import yaml

from .evaluation import run_online_evaluation
from .dynamic_models import load_dynamic_tokenizer
from .training import resolve_device


TOKENIZER_METHOD = "event"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_directory(config: dict) -> Path:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return Path(config.get("output_root", "runs")) / f"{config['run_name']}_{timestamp}"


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
    from .pogema_data import generate_pogema_dataset

    return generate_pogema_dataset(config, Path(config.get("data_dir", "data")))


def train_tokenizers(config: dict, run_dir: Path, device: torch.device) -> dict:
    from .dynamic_training import train_dynamic_tokenizer
    init_from = run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt"
    return {
        TOKENIZER_METHOD: train_dynamic_tokenizer(
            Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD,
            config["data"], config["tokenizer"], device, int(config["seed"]),
            init_from=init_from if init_from.exists() else None,
        )[1]
    }


def train_policy(config: dict, run_dir: Path, device: torch.device) -> dict:
    tokenizer = load_dynamic_tokenizer(str(run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt"), device)
    from .dynamic_training import train_dynamic_policy
    policy_checkpoint, result = train_dynamic_policy(
        tokenizer, Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD,
        config["data"], config["policy"], device, int(config["seed"]), source_method="event",
    )
    from .dynamic_models import OnlineDualToken, load_dynamic_policy
    from .online_learning import _save_system

    policy = load_dynamic_policy(str(policy_checkpoint), device)
    system = OnlineDualToken(tokenizer, policy).to(device).eval()
    _save_system(system, tokenizer, run_dir / "models" / "online_dual_init.pt")
    _save_system(system, tokenizer, run_dir / "models" / "online_dual_online.pt")
    return {TOKENIZER_METHOD: result}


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


def _compact_online_summary(result: dict) -> dict:
    history = result.get("history", []) if isinstance(result, dict) else []
    if not history:
        return {"iterations": 0}
    last = history[-1]
    keys = (
        "iteration", "decoder_loss", "decoder_reward_score",
        "decoder_goal_completion_rate", "decoder_progress_reward",
        "decoder_invalid_static_rate", "decoder_dynamic_block_rate",
        "decoder_tick_progress_reward", "decoder_latent_consistency_mse",
        "decoder_segments", "decoder_ppo_approx_kl",
        "decoder_ppo_clip_fraction", "decoder_ppo_updates",
        "decoder_mappo_actor_loss", "decoder_mappo_central_value_loss",
        "decoder_mappo_entropy",
        "policy_behavior_action_loss", "policy_termination_duration_loss",
        "probe_avg_throughput", "probe_token_static_rejections",
        "probe_token_reservation_rejections", "probe_token_full_policy_completion_rate",
    )
    return {"iterations": len(history), "last": {key: last[key] for key in keys if key in last}}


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


def _compact_policy_il_summary(result: dict) -> dict:
    keys = (
        "n_anchors", "n_segments", "behavior_action_loss",
        "termination_duration_loss", "action_accuracy",
        "first_action_accuracy", "exact_segment_accuracy", "endpoint_accuracy",
        "predicted_mean_duration", "expert_mean_duration",
        "n_anchor_groups", "mean_anchors_per_group", "anchor_density_counts",
        "mean_anchor_priority", "rhcr_calls",
        "val_loss", "val_behavior_action_loss", "best_epoch", "epochs",
    )
    return {key: result[key] for key in keys if key in result}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Token-LMAPF reproducible pipeline")
    parser.add_argument(
        "command",
        nargs="+",
        help="One or more pipeline steps to run in order, space- or comma-separated: "
        "generate, train-tokenizer, train-policy, policy-il, decoder-rl, train-online-dual, evaluate",
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/quick.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run_dir = args.run_dir if args.run_dir is not None else run_directory(config)
    snapshot(args.config, config, run_dir)
    device = resolve_device(config.get("device", "auto"))

    valid_commands = {"generate", "train-tokenizer", "train-policy", "policy-il", "decoder-rl", "train-online-dual", "evaluate"}
    commands: list[str] = []
    for token in args.command:
        for part in token.split(","):
            part = part.strip()
            if part:
                if part not in valid_commands:
                    parser.error(f"unknown command {part!r}; choose from {sorted(valid_commands)}")
                commands.append(part)

    for command in commands:
        if command == "generate":
            print(json.dumps({"stage": "generate", "data": generate(config, run_dir)}, indent=2))
        if command == "train-tokenizer":
            results = train_tokenizers(config, run_dir, device)
            print(json.dumps({"stage": "train-tokenizer", "event": _compact_training_summary(results[TOKENIZER_METHOD])}, indent=2))
        if command == "train-policy":
            results = train_policy(config, run_dir, device)
            print(json.dumps({"stage": "train-policy", "event": _compact_training_summary(results[TOKENIZER_METHOD])}, indent=2))
        if command == "policy-il":
            from .online_learning import run_policy_il_stage

            checkpoint, result = run_policy_il_stage(
                run_dir / "models" / "online_dual_init.pt",
                run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt",
                run_dir / "models" / f"policy_{TOKENIZER_METHOD}.pt",
                Path(config.get("data_dir", "data")), run_dir, "online",
                config["data"], config, device, int(config["seed"]),
            )
            print(json.dumps({"stage": "policy-il", "checkpoint": str(checkpoint), **_compact_policy_il_summary(result)}, indent=2))
        if command == "decoder-rl":
            from .online_learning import run_decoder_rl_stage

            checkpoint, result = run_decoder_rl_stage(
                run_dir / "models" / "online_dual_init.pt",
                run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt",
                run_dir / "models" / f"policy_{TOKENIZER_METHOD}.pt",
                Path(config.get("data_dir", "data")), run_dir, "online",
                config["data"], config, device, int(config["seed"]),
            )
            print(json.dumps({"stage": "decoder-rl", "checkpoint": str(checkpoint), **_compact_decoder_rl_summary(result)}, indent=2))
        if command == "train-online-dual":
            from .online_learning import train_online_dual_online

            checkpoint, result = train_online_dual_online(
                run_dir / "models" / "online_dual_init.pt",
                run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt",
                run_dir / "models" / f"policy_{TOKENIZER_METHOD}.pt",
                Path(config.get("data_dir", "data")), run_dir, "online",
                config["data"], config, device, int(config["seed"]),
            )
            print(json.dumps({"stage": "train-online-dual", "checkpoint": str(checkpoint), **_compact_online_summary(result)}, indent=2))
        if command == "evaluate":
            online = run_online_evaluation(run_dir, config, device)
            print(json.dumps({"stage": "evaluate", "online": online}, indent=2))


if __name__ == "__main__":
    main()
