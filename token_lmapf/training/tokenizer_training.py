from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from ..data.datasets import MMapRecurrentContextDataset, SegmentDataset
from ..models.tokenizer_models import (
    ConditionalAutoencoder,
    ConditionalAutoencoderConfig,
)
from ..core.constants import ACTION_TO_DELTA
from ..core.geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch
from .runtime import seed_everything


def _loader(dataset, cfg: dict, device: torch.device, shuffle: bool) -> DataLoader:
    workers = int(cfg.get("num_workers", 0))
    kwargs = {
        "batch_size": int(cfg["batch_size"]),
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    return DataLoader(dataset, **kwargs)


def _to(batch: dict, device: torch.device, *names: str):
    return [batch[name].to(device, non_blocking=device.type == "cuda") for name in names]



def _tokenizer_config(data_cfg: dict, cfg: dict) -> ConditionalAutoencoderConfig:
    return ConditionalAutoencoderConfig(
        hidden_dim=int(cfg.get("hidden_dim", 256)), max_len=int(data_cfg["max_segment_len"]),
        reconstruction_weight=float(cfg.get("reconstruction_weight", 1.0)),
        token_margin_weight=float(cfg.get("token_margin_weight", .5)), token_margin=float(cfg.get("token_margin", .25)),
        intent_heads=int(cfg.get("intent_heads", 4)),
        intent_layers=int(cfg.get("intent_layers", 2)),
        intent_feedforward_dim=int(cfg.get("intent_feedforward_dim", 384)),
        intent_dropout=float(cfg.get("intent_dropout", .1)),
        planner_heads=int(cfg.get("planner_heads", 4)),
        planner_layers=int(cfg.get("planner_layers", 2)),
        planner_feedforward_dim=int(cfg.get("planner_feedforward_dim", 384)),
        planner_dropout=float(cfg.get("planner_dropout", .1)),
        latent_dim=int(cfg.get("latent_dim", 32)),
        action_embedding_dim=int(cfg.get("action_embedding_dim", 32)),
    )


def _tokenizer_step(model: ConditionalAutoencoder, batch: dict, device: torch.device):
    patch, dynamic, distance, actions, lengths, semantics, goal = _to(
        batch, device, "patch", "dynamic", "distance", "actions", "length", "semantic_id", "goal_delta"
    )
    sequence = batch.get("context_sequence")
    if sequence is not None:
        sequence = sequence.to(device, non_blocking=device.type == "cuda")
    decode_frames = batch.get("decode_frames")
    if decode_frames is not None:
        decode_frames = decode_frames.to(device, non_blocking=device.type == "cuda")
    return model(
        patch, distance, actions, lengths, semantics, dynamic=dynamic,
        decode_frames=decode_frames, goal_delta=goal,
        context_sequence=sequence, burn_in=int(batch.get("burn_in", torch.tensor([0]))[0]),
    )


@torch.no_grad()
def tokenizer_metrics(
    model: ConditionalAutoencoder, loader: DataLoader, device: torch.device,
    *, desc: str = "tokenizer validation",
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    samples = tokens = correct = exact = 0
    negative_changed = 0
    for batch in tqdm(loader, total=len(loader), desc=desc, leave=False):
        output = _tokenizer_step(model, batch, device)
        size = len(batch["length"])
        for name in ("loss", "true_vs_swap_gap"):
            sums[name] = sums.get(name, 0.0) + float(output[name]) * size
        predicted, targets = output["logits"].argmax(-1), output["targets"]
        mask = targets != -100
        correct += int(((predicted == targets) & mask).sum())
        tokens += int(mask.sum())
        exact += int((((predicted == targets) | ~mask).all(1)).sum())
        negative_changed += int((output["negative_logits"].argmax(-1) != predicted).any(1).sum())
        samples += size
    result = {"loss": sums["loss"] / max(samples, 1), "true_vs_swap_gap": sums["true_vs_swap_gap"] / max(samples, 1)}
    result.update({
        "token_accuracy": correct / max(tokens, 1), "exact_reconstruction": exact / max(samples, 1),
        "negative_latent_action_disagreement": negative_changed / max(samples, 1),
    })
    return result


def train_tokenizer(
    data_dir: Path, run_dir: Path, method: str, data_cfg: dict, cfg: dict,
    device: torch.device, seed: int, init_from: Path | None = None,
    output_path: Path | None = None,
):
    seed_everything(seed)
    raw_datasets = {
        split: SegmentDataset(data_dir / f"segments_{method}_{split}.jsonl", int(data_cfg["max_segment_len"]))
        for split in ("train", "val", "test")
    }
    datasets = {
        split: MMapRecurrentContextDataset(
            data, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
        for split, data in raw_datasets.items()
    }
    validation_samples = max(1, int(cfg.get("validation_samples", 20_000)))
    validation_seed = int(cfg.get("validation_seed", seed + 91_337))
    validation_generator = torch.Generator().manual_seed(validation_seed)
    validation_indices = torch.randperm(
        len(datasets["val"]), generator=validation_generator,
    )[: min(validation_samples, len(datasets["val"]))]
    datasets["val"] = Subset(
        datasets["val"], validation_indices.tolist(),
    )
    loaders = {split: _loader(data, cfg, device, split == "train") for split, data in datasets.items()}
    model = ConditionalAutoencoder(_tokenizer_config(data_cfg, cfg)).to(device)
    if init_from is not None:
        # Warm start from a previous checkpoint: the architecture is
        # identical, only the decode-conditioning input distribution changes.
        checkpoint = torch.load(str(init_from), map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
        if missing or unexpected:
            raise ValueError(f"warm-start checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 3e-4)))
    best, best_state, history = math.inf, None, []
    early_stopping_patience = int(cfg.get("early_stopping_patience", 0))
    early_stopping_min_delta = float(cfg.get("early_stopping_min_delta", 0.001))
    stale = 0
    for epoch in range(1, int(cfg.get("epochs", 20)) + 1):
        model.train(); total = seen = 0
        for batch in tqdm(loaders["train"], desc=f"dual tokenizer {epoch}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            output = _tokenizer_step(model, batch, device)
            output["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("max_grad_norm", 5.0)))
            optimizer.step()
            size = len(batch["length"]); total += float(output["loss"].detach()) * size; seen += size
        validation = tokenizer_metrics(
            model, loaders["val"], device, desc=f"validate tokenizer {epoch}",
        )
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **{f"val_{k}": v for k, v in validation.items()}}
        history.append(row)
        print(json.dumps({
            "stage": "train_tokenizer", "epoch": epoch,
            "train_loss": row["train_loss"],
            "val_loss": row["val_loss"],
            "val_token_accuracy": row.get("val_token_accuracy", 0.0),
            "val_exact_reconstruction": row.get("val_exact_reconstruction", 0.0),
        }))
        if validation["loss"] < best - early_stopping_min_delta:
            best = validation["loss"]
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if early_stopping_patience > 0 and stale >= early_stopping_patience:
            print(json.dumps({
                "stage": "train_tokenizer",
                "early_stop": True,
                "epoch": epoch,
                "best_val_loss": best,
            }))
            break
    if best_state is None:
        raise RuntimeError("tokenizer produced no checkpoint")
    model.load_state_dict(best_state); model.to(device).eval()
    checkpoint = output_path or (run_dir / "models" / f"tokenizer_{method}.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint(), checkpoint)
    result = {"method": method, "architecture": "deterministic_spatial_tokenizer", "best_val_loss": best,
              "test": tokenizer_metrics(model, loaders["test"], device, desc="test tokenizer"), "history": history}
    metrics = run_dir / "metrics" / f"tokenizer_{method}.json"; metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result


def evaluate_tokenizer_checkpoint(
    checkpoint_path: Path, data_dir: Path, run_dir: Path, method: str,
    data_cfg: dict, cfg: dict, device: torch.device,
):
    from ..models.tokenizer_models import load_tokenizer
    model = load_tokenizer(str(checkpoint_path), device)
    segments = SegmentDataset(data_dir / f"segments_{method}_test.jsonl", int(data_cfg["max_segment_len"]))
    dataset = RecurrentContextDataset(
            segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
    metrics = tokenizer_metrics(
        model, _loader(dataset, cfg, device, False), device,
        desc="recheck tokenizer",
    )
    path = run_dir / "metrics" / f"tokenizer_{method}_recheck.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"method": method, "checkpoint": str(checkpoint_path), "test": metrics}, indent=2), encoding="utf-8")
    return metrics
