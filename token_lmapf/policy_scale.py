from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import torch
import yaml

from .models import load_tokenizer
from .training import resolve_device, train_policy


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Controlled policy-capacity/epoch experiment with a frozen tokenizer")
    parser.add_argument("--source-run", type=Path, default=Path("runs/pogema_vq_prefix_min3_mild35_seed7"))
    parser.add_argument("--output", type=Path, default=Path("runs/pogema_vq_prefix_mild35_policy100"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--map-channels", type=int, choices=[3, 4, 5], default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    config = yaml.safe_load((args.source_run / "config.yaml").read_text(encoding="utf-8"))
    config["run_name"] = args.output.name
    config["source_run"] = str(args.source_run)
    config["policy"]["epochs"] = args.epochs
    if args.hidden_dim is not None:
        config["policy"]["hidden_dim"] = args.hidden_dim
    if args.map_channels is not None:
        config["policy"]["map_channels"] = args.map_channels
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "models").mkdir(exist_ok=True)
    (args.output / "metrics").mkdir(exist_ok=True)
    (args.output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    method = "event_prefix"
    source_tokenizer = args.source_run / "models" / f"tokenizer_{method}.pt"
    target_tokenizer = args.output / "models" / f"tokenizer_{method}.pt"
    shutil.copy2(source_tokenizer, target_tokenizer)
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
        "source_tokenizer": str(source_tokenizer),
        "source_tokenizer_sha256": _sha256(source_tokenizer),
        "method": method,
        "epochs": args.epochs,
        "hidden_dim": config["policy"]["hidden_dim"],
        "map_channels": config["policy"].get("map_channels", 3),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    device = resolve_device(args.device)
    tokenizer = load_tokenizer(str(target_tokenizer), device)
    checkpoint, result = train_policy(
        tokenizer,
        args.source_run / "data",
        args.output,
        method,
        config["data"],
        config["policy"],
        device,
        int(config["seed"]),
        source_method="event",
    )
    print(json.dumps({"checkpoint": str(checkpoint), "test": result["test"], "manifest": str(args.output / 'manifest.json')}, indent=2))


if __name__ == "__main__":
    main()
