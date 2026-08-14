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
from .models import load_tokenizer
from .training import evaluate_tokenizer_checkpoint, policy_supervision_method, resolve_device, train_policy, train_tokenizer
from .grpo import train_grpo


TOKENIZER_METHOD = "event_prefix"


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
    return {
        TOKENIZER_METHOD: train_tokenizer(
            Path(config.get("data_dir", "data")), run_dir, TOKENIZER_METHOD, config["data"], config["tokenizer"], device, int(config["seed"])
        )[1]
    }


def train_policies(config: dict, run_dir: Path, device: torch.device) -> dict:
    tokenizer = load_tokenizer(str(run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt"), device)
    return {
        TOKENIZER_METHOD: train_policy(
            tokenizer,
            Path(config.get("data_dir", "data")),
            run_dir,
            TOKENIZER_METHOD,
            config["data"],
            config["policy"],
            device,
            int(config["seed"]),
            source_method=policy_supervision_method(TOKENIZER_METHOD),
        )[1]
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Token-LMAPF reproducible pipeline")
    parser.add_argument(
        "command",
        nargs="+",
        help="One or more pipeline steps to run in order, space- or comma-separated: "
        "generate, train-tokenizer, train-policy, train-grpo, evaluate-offline, evaluate, all, doctor",
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/quick.yaml"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run_dir = args.run_dir if args.run_dir is not None else run_directory(config)
    snapshot(args.config, config, run_dir)
    device = resolve_device(config.get("device", "auto"))

    valid_commands = {"generate", "train-tokenizer", "train-policy", "train-grpo", "evaluate-offline", "evaluate", "all", "doctor"}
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
            tokenizer = load_tokenizer(str(run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt"), device)
            source = run_dir / "models" / f"policy_{TOKENIZER_METHOD}.pt"
            checkpoint, result = train_grpo(
                tokenizer, source, Path(config.get("data_dir", "data")), run_dir,
                config["grpo"], config["policy"], int(config["data"]["patch_radius"]),
                device, int(config["seed"]),
            )
            print(json.dumps({"grpo_checkpoint": str(checkpoint), "last": result["iterations"][-1]}, indent=2))
        if command == "evaluate-offline":
            results = {
                TOKENIZER_METHOD: evaluate_tokenizer_checkpoint(
                    run_dir / "models" / f"tokenizer_{TOKENIZER_METHOD}.pt",
                    Path(config.get("data_dir", "data")),
                    run_dir,
                    TOKENIZER_METHOD,
                    int(config["data"]["max_segment_len"]),
                    int(config["tokenizer"]["batch_size"]),
                    device,
                    int(config["seed"]),
                    num_workers=int(config["tokenizer"].get("num_workers", 0)),
                )
            }
            print(json.dumps({"offline_recheck": results}, indent=2))
        if command in ("evaluate", "all"):
            online = run_online_evaluation(run_dir, config, device)
            print(json.dumps({"online": online}, indent=2))


if __name__ == "__main__":
    main()
