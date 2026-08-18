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
from .grpo import train_grpo
from .ctde import train_ctde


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
    return {
        TOKENIZER_METHOD: train_dynamic_tokenizer(
            Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD, config["data"], config["tokenizer"], device, int(config["seed"])
        )[1]
    }


def train_policies(config: dict, run_dir: Path, device: torch.device) -> dict:
    tokenizer = load_dynamic_tokenizer(str(run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt"), device)
    from .dynamic_training import train_dynamic_policy
    _, result = train_dynamic_policy(
        tokenizer, Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD,
        config["data"], config["policy"], device, int(config["seed"]), source_method="event",
    )
    return {TOKENIZER_METHOD: result}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Token-LMAPF reproducible pipeline")
    parser.add_argument(
        "command",
        nargs="+",
        help="One or more pipeline steps to run in order, space- or comma-separated: "
        "generate, train-tokenizer, train-policy, train-grpo, train-ctde, evaluate-offline, evaluate, all, doctor",
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/quick.yaml"))
    parser.add_argument("--grpo-iterations", type=int, default=None)
    parser.add_argument("--grpo-learning-rate", type=float, default=None)
    parser.add_argument("--grpo-resume", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ctde-iterations", type=int, default=None)
    parser.add_argument("--ctde-actor-learning-rate", type=float, default=None)
    parser.add_argument("--ctde-resume", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.grpo_iterations is not None:
        if args.grpo_iterations < 1:
            parser.error("--grpo-iterations must be positive")
        config["grpo"]["iterations"] = args.grpo_iterations
    if args.grpo_learning_rate is not None:
        if args.grpo_learning_rate <= 0:
            parser.error("--grpo-learning-rate must be positive")
        config["grpo"]["learning_rate"] = args.grpo_learning_rate
    if args.grpo_resume is not None:
        config["grpo"]["resume"] = args.grpo_resume
    if args.ctde_iterations is not None:
        if args.ctde_iterations < 1:
            parser.error("--ctde-iterations must be positive")
        config["ctde"]["iterations"] = args.ctde_iterations
    if args.ctde_actor_learning_rate is not None:
        if args.ctde_actor_learning_rate <= 0:
            parser.error("--ctde-actor-learning-rate must be positive")
        config["ctde"]["actor_learning_rate"] = args.ctde_actor_learning_rate
    if args.ctde_resume is not None:
        config["ctde"]["resume"] = args.ctde_resume
    run_dir = args.run_dir if args.run_dir is not None else run_directory(config)
    snapshot(args.config, config, run_dir)
    device = resolve_device(config.get("device", "auto"))

    valid_commands = {"generate", "train-tokenizer", "train-policy", "train-grpo", "train-ctde", "train-online-dual-sft", "train-online-dual", "evaluate-offline", "evaluate", "all", "doctor"}
    commands: list[str] = []
    for token in args.command:
        for part in token.split(","):
            part = part.strip()
            if part:
                if part not in valid_commands:
                    parser.error(f"unknown command {part!r}; choose from {sorted(valid_commands)}")
                commands.append(part)

    for command in commands:
        if command == "doctor":
            print(json.dumps({
                "device": str(device),
                "inference_device": str(config.get("evaluation", {}).get("inference_device", device)),
                "cuda": torch.cuda.is_available(),
                "run_dir": str(run_dir),
            }, indent=2))
            continue
        if command in ("generate", "all"):
            print(json.dumps({"data": generate(config, run_dir)}, indent=2))
        if command in ("train-tokenizer", "all"):
            results = train_tokenizers(config, run_dir, device)
            print(json.dumps({"tokenizers": {key: value["test"] for key, value in results.items()}}, indent=2))
        if command in ("train-policy", "all"):
            results = train_policies(config, run_dir, device)
            print(json.dumps({"policies": {key: value["test"] for key, value in results.items()}}, indent=2))
        if command == "train-grpo":
            tokenizer = load_dynamic_tokenizer(str(run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt"), device)
            source = run_dir / "models" / f"policy_{TOKENIZER_METHOD}.pt"
            checkpoint, result = train_grpo(
                tokenizer, source, Path(config.get("data_dir", "data")), run_dir,
                config["grpo"], int(config["data"]["patch_radius"]),
                device, int(config["seed"]),
            )
            print(json.dumps({"grpo_checkpoint": str(checkpoint), "last": result["iterations"][-1]}, indent=2))
        if command == "train-ctde":
            tokenizer = load_dynamic_tokenizer(str(run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt"), device)
            source = run_dir / "models" / f"policy_{TOKENIZER_METHOD}.pt"
            checkpoint, result = train_ctde(
                tokenizer, source, Path(config.get("data_dir", "data")), run_dir,
                config["ctde"], int(config["data"]["patch_radius"]),
                device, int(config["seed"]), full_config=config,
            )
            print(json.dumps({"ctde_checkpoint": str(checkpoint), "last": result["iterations"][-1]}, indent=2))
        if command == "train-online-dual-sft":
            # Offline SFT of the online-dual system (docs/onlineML.md §4.2):
            # continuous expert trajectories, both GRUs, decoder termination.
            # The dual system initializes from the tokenizer/SFT-policy of a
            # completed legacy run (online_sft.source_run); the new run dir
            # holds no tokenizer/policy checkpoints of its own.
            from .dynamic_training import train_online_dual_sft

            source = Path(config.get("online_sft", {}).get("source_run", "runs/stepwise_event_cb32_c12"))
            checkpoint, result = train_online_dual_sft(
                source / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt",
                source / "models" / f"policy_{TOKENIZER_METHOD}.pt",
                Path(config.get("data_dir", "data")), run_dir, "sft",
                config["data"], config.get("online_sft", {}),
                device, int(config["seed"]),
            )
            print(json.dumps({"online_dual_sft_checkpoint": str(checkpoint), "test": result.get("test", {})}, indent=2))
        if command == "train-online-dual":
            # Online learning (docs/onlineML.md §五-§七): anchor rollouts with
            # the current controller, RHCR expert branches, alternating
            # low(3)/high(1) updates. Reads the SFT checkpoint written by
            # train-online-dual-sft; the tokenizer + SFT policy (twin encoder
            # and backbone init) come from online_sft.source_run.
            from .online_learning import train_online_dual_online

            source = Path(config.get("online_sft", {}).get("source_run", "runs/stepwise_event_cb32_c12"))
            checkpoint, result = train_online_dual_online(
                run_dir / "models" / f"online_dual_sft.pt",
                source / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt",
                source / "models" / f"policy_{TOKENIZER_METHOD}.pt",
                Path(config.get("data_dir", "data")), run_dir, "online",
                config["data"], config, device, int(config["seed"]),
            )
            print(json.dumps({"online_dual_checkpoint": str(checkpoint), "iterations": len(result["history"])}, indent=2))
        if command == "evaluate-offline":
            from .dynamic_training import evaluate_dynamic_tokenizer_checkpoint
            result = evaluate_dynamic_tokenizer_checkpoint(
                run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt",
                Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD,
                config["data"], config["tokenizer"], device,
            )
            print(json.dumps({"offline_recheck": {TOKENIZER_METHOD: result}}, indent=2))
            continue
        if command in ("evaluate", "all"):
            online = run_online_evaluation(run_dir, config, device)
            print(json.dumps({"online": online}, indent=2))


if __name__ == "__main__":
    main()
