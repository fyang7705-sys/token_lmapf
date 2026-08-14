from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .datasets import SegmentDataset
from .dynamic_models import (
    DynamicDualVQVAE,
    DynamicTokenizerConfig,
    RecurrentDualTokenPolicy,
    policy_from_tokenizer,
)
from .constants import ACTION_TO_DELTA
from .geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch
from .training import seed_everything


def _loader(dataset, cfg: dict, device: torch.device, shuffle: bool) -> DataLoader:
    workers = int(cfg.get("num_workers", 0))
    return DataLoader(
        dataset, batch_size=int(cfg["batch_size"]), shuffle=shuffle, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
    )


def _to(batch: dict, device: torch.device, *names: str):
    return [batch[name].to(device, non_blocking=device.type == "cuda") for name in names]


class RecurrentContextDataset(torch.utils.data.Dataset):
    """Construct causal per-tick observations from the expert episode."""

    def __init__(self, segments: SegmentDataset, burn_in: int, recurrence: int):
        self.segments, self.burn_in, self.recurrence = segments, burn_in, recurrence
        self._fields = {}

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, index):
        import numpy as np
        item = self.segments[index]
        rows, cols = item["patch"].shape[-2:]
        radius = rows // 2
        episode = str(self.segments.episode_ids[index])
        trajectories = self.segments._position_trajectories()[episode]
        grid = self.segments._global_maps()[episode]
        focal, now = int(self.segments.agent_ids[index]), int(self.segments.t_starts[index])
        target = tuple(int(v) for v in self.segments.target[index])
        key = (episode, target)
        if key not in self._fields:
            self._fields[key] = distance_field(grid, target)
        frames = []
        for source_time in range(now - self.burn_in - self.recurrence + 1, now + 1):
            tick = max(0, source_time)
            ego_trace = trajectories[focal]
            position = tuple(int(v) for v in ego_trace[min(tick, len(ego_trace) - 1)])
            patch = mark_target_patch(extract_patch(grid, position, radius), position, target, radius)
            dynamic = np.zeros((rows, cols), dtype=np.float32)
            for agent, trajectory in enumerate(trajectories):
                if agent == focal:
                    continue
                other = tuple(int(v) for v in trajectory[min(tick, len(trajectory) - 1)])
                x, y = other[0] - position[0] + radius, other[1] - position[1] + radius
                if 0 <= x < rows and 0 <= y < cols:
                    dynamic[x, y] = 1.0
            guidance = distance_patch_from_field(self._fields[key], position, radius)
            frames.append(torch.from_numpy(np.stack((patch, dynamic, guidance)).astype(np.float32)))
        item["context_sequence"] = torch.stack(frames)
        item["burn_in"] = torch.tensor(self.burn_in, dtype=torch.long)
        return item


def _tokenizer_config(data_cfg: dict, cfg: dict) -> DynamicTokenizerConfig:
    return DynamicTokenizerConfig(
        geometry_codebook_size=int(cfg.get("geometry_codebook_size", 48)),
        coordination_codebook_size=int(cfg.get("coordination_codebook_size", 16)),
        geometry_embedding_dim=int(cfg.get("geometry_embedding_dim", 32)),
        coordination_embedding_dim=int(cfg.get("coordination_embedding_dim", 24)),
        hidden_dim=int(cfg.get("hidden_dim", 256)), max_len=int(data_cfg["max_segment_len"]),
        commitment_beta=float(cfg.get("commitment_beta", .25)),
        reconstruction_weight=float(cfg.get("reconstruction_weight", 1.0)),
        length_weight=float(cfg.get("length_weight", .5)), diversity_weight=float(cfg.get("diversity_weight", .1)),
        token_margin_weight=float(cfg.get("token_margin_weight", .5)), token_margin=float(cfg.get("token_margin", .25)),
        cycle_weight=float(cfg.get("cycle_weight", .25)), geometry_weight=float(cfg.get("geometry_weight", .25)),
        coordination_weight=float(cfg.get("coordination_weight", .25)), decoder_heads=int(cfg.get("decoder_heads", 4)),
        decoder_layers=int(cfg.get("decoder_layers", 2)),
        decoder_feedforward_dim=int(cfg.get("decoder_feedforward_dim", 512)),
        decoder_dropout=float(cfg.get("decoder_dropout", .1)),
    )


def _tokenizer_step(model: DynamicDualVQVAE, batch: dict, device: torch.device):
    patch, dynamic, distance, actions, lengths, semantics, goal = _to(
        batch, device, "patch", "dynamic", "distance", "actions", "length", "semantic_id", "goal_delta"
    )
    sequence = batch.get("context_sequence")
    if sequence is not None:
        sequence = sequence.to(device, non_blocking=device.type == "cuda")
    return model(
        patch, distance, actions, lengths, semantics, dynamic=dynamic, goal_delta=goal,
        context_sequence=sequence, burn_in=int(batch.get("burn_in", torch.tensor([0]))[0]),
    )


@torch.no_grad()
def dynamic_tokenizer_metrics(model: DynamicDualVQVAE, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    samples = tokens = correct = exact = length_correct = geometry_cycle_correct = coordination_cycle_correct = 0
    geometry_swap_changed = coordination_swap_changed = 0
    geometry_codes: list[torch.Tensor] = []
    coordination_codes: list[torch.Tensor] = []
    for batch in loader:
        output = _tokenizer_step(model, batch, device)
        size = len(batch["length"])
        for name in ("loss", "true_vs_swap_gap"):
            sums[name] = sums.get(name, 0.0) + float(output[name]) * size
        predicted, targets = output["logits"].argmax(-1), output["targets"]
        mask = targets != -100
        correct += int(((predicted == targets) & mask).sum())
        tokens += int(mask.sum())
        exact += int((((predicted == targets) | ~mask).all(1)).sum())
        length_correct += int((output["length_logits"].argmax(-1) == output["length_targets"]).sum())
        geometry_cycle_correct += int((output["geometry_cycle_logits"].argmax(-1) == output["geometry_codes"]).sum())
        coordination_cycle_correct += int((output["coordination_cycle_logits"].argmax(-1) == output["coordination_codes"]).sum())
        geometry_swap_changed += int((output["geometry_swap_logits"].argmax(-1) != predicted).any(1).sum())
        coordination_swap_changed += int((output["coordination_swap_logits"].argmax(-1) != predicted).any(1).sum())
        geometry_codes.append(output["geometry_codes"].cpu())
        coordination_codes.append(output["coordination_codes"].cpu())
        samples += size
    geo = torch.cat(geometry_codes) if geometry_codes else torch.empty(0, dtype=torch.long)
    coord = torch.cat(coordination_codes) if coordination_codes else torch.empty(0, dtype=torch.long)
    def perplexity(codes: torch.Tensor, size: int) -> float:
        counts = torch.bincount(codes, minlength=size).float()
        probabilities = counts[counts > 0] / counts.sum().clamp_min(1)
        return float(torch.exp(-(probabilities * probabilities.log()).sum())) if len(probabilities) else 0.0
    result = {"loss": sums["loss"] / max(samples, 1), "true_vs_swap_gap": sums["true_vs_swap_gap"] / max(samples, 1)}
    result.update({
        "token_accuracy": correct / max(tokens, 1), "exact_reconstruction": exact / max(samples, 1),
        "length_accuracy": length_correct / max(samples, 1),
        "geometry_active_ratio": geo.unique().numel() / model.config.geometry_codebook_size,
        "coordination_active_ratio": coord.unique().numel() / model.config.coordination_codebook_size,
        "geometry_perplexity": perplexity(geo, model.config.geometry_codebook_size),
        "coordination_perplexity": perplexity(coord, model.config.coordination_codebook_size),
        "geometry_cycle_accuracy": geometry_cycle_correct / max(samples, 1),
        "coordination_cycle_accuracy": coordination_cycle_correct / max(samples, 1),
        "geometry_swap_action_disagreement": geometry_swap_changed / max(samples, 1),
        "coordination_swap_action_disagreement": coordination_swap_changed / max(samples, 1),
    })
    return result


def train_dynamic_tokenizer(
    data_dir: Path, run_dir: Path, method: str, data_cfg: dict, cfg: dict,
    device: torch.device, seed: int,
):
    seed_everything(seed)
    raw_datasets = {
        split: SegmentDataset(data_dir / f"segments_{method}_{split}.jsonl", int(data_cfg["max_segment_len"]))
        for split in ("train", "val", "test")
    }
    datasets = {
        split: RecurrentContextDataset(data, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)))
        for split, data in raw_datasets.items()
    }
    loaders = {split: _loader(data, cfg, device, split == "train") for split, data in datasets.items()}
    model = DynamicDualVQVAE(_tokenizer_config(data_cfg, cfg)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 3e-4)))
    best, best_state, history = math.inf, None, []
    for epoch in range(1, int(cfg.get("epochs", 20)) + 1):
        model.train(); total = seen = 0
        for batch in tqdm(loaders["train"], desc=f"dual tokenizer {epoch}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            output = _tokenizer_step(model, batch, device)
            output["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("max_grad_norm", 5.0)))
            optimizer.step()
            size = len(batch["length"]); total += float(output["loss"].detach()) * size; seen += size
        validation = dynamic_tokenizer_metrics(model, loaders["val"], device)
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **{f"val_{k}": v for k, v in validation.items()}}
        history.append(row); print(json.dumps(row))
        if validation["loss"] < best:
            best = validation["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("dynamic tokenizer produced no checkpoint")
    model.load_state_dict(best_state); model.to(device).eval()
    checkpoint = run_dir / "models" / f"tokenizer_{method}.pt"; checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint(), checkpoint)
    result = {"method": method, "architecture": "dynamic_dual", "best_val_loss": best,
              "test": dynamic_tokenizer_metrics(model, loaders["test"], device), "history": history}
    metrics = run_dir / "metrics" / f"tokenizer_{method}.json"; metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result


def evaluate_dynamic_tokenizer_checkpoint(
    checkpoint_path: Path, data_dir: Path, run_dir: Path, method: str,
    data_cfg: dict, cfg: dict, device: torch.device,
):
    from .dynamic_models import load_dynamic_tokenizer
    model = load_dynamic_tokenizer(str(checkpoint_path), device)
    segments = SegmentDataset(data_dir / f"segments_{method}_test.jsonl", int(data_cfg["max_segment_len"]))
    dataset = RecurrentContextDataset(segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)))
    metrics = dynamic_tokenizer_metrics(model, _loader(dataset, cfg, device, False), device)
    path = run_dir / "metrics" / f"tokenizer_{method}_recheck.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"method": method, "checkpoint": str(checkpoint_path), "test": metrics}, indent=2), encoding="utf-8")
    return metrics


class DynamicPolicyDataset(torch.utils.data.Dataset):
    def __init__(self, segments: SegmentDataset, labels: torch.Tensor, burn_in: int, recurrence: int):
        self.segments, self.labels = segments, labels.cpu()
        self.context = RecurrentContextDataset(segments, burn_in, recurrence)
    def __len__(self): return len(self.segments)
    def __getitem__(self, index):
        item = self.context[index]; item["token"] = self.labels[index]; return item


@torch.no_grad()
def _labels(tokenizer: DynamicDualVQVAE, segments: SegmentDataset, cfg: dict, device: torch.device):
    output = []
    recurrent = RecurrentContextDataset(segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)))
    for batch in _loader(recurrent, cfg, device, False):
        patch, dynamic, distance, actions, lengths = _to(batch, device, "patch", "dynamic", "distance", "actions", "length")
        encoded = tokenizer.encode(
            patch, distance, actions, lengths, dynamic,
            context_sequence=batch["context_sequence"].to(device), burn_in=int(batch["burn_in"][0]),
        )
        output.append(tokenizer.join_codes(encoded[2], encoded[5]).cpu())
    return torch.cat(output)


@torch.no_grad()
def dynamic_policy_metrics(
    model: RecurrentDualTokenPolicy, tokenizer: DynamicDualVQVAE,
    loader: DataLoader, device: torch.device,
):
    model.eval(); tokenizer.eval()
    totals = {name: 0.0 for name in (
        "loss", "joint_top1", "joint_top5", "geometry_top1",
        "coordination_given_geometry_top1", "first_action_accuracy",
        "action_accuracy", "length_accuracy", "exact_action_sequence", "endpoint_accuracy",
    )}
    total = action_total = 0
    deltas = torch.tensor([ACTION_TO_DELTA[i] for i in range(len(ACTION_TO_DELTA))], device=device)
    for batch in loader:
        patch, dynamic, distance, goal, target, actions, lengths = _to(
            batch, device, "patch", "dynamic", "distance", "goal_delta", "token", "actions", "length"
        )
        sequence = batch["context_sequence"].to(device, non_blocking=device.type == "cuda")
        logits, state, _ = model(
            patch, goal, dynamic, distance, context_sequence=sequence,
            burn_in=int(batch["burn_in"][0]), return_state=True,
        )
        size = len(target)
        geometry_size = model.config.geometry_codebook_size
        coordination_size = model.config.coordination_codebook_size
        joint = logits.view(size, geometry_size, coordination_size)
        target_geometry = torch.div(target, coordination_size, rounding_mode="floor")
        target_coordination = target % coordination_size
        predicted_codes = logits.argmax(-1)
        predicted_geometry, predicted_coordination = tokenizer.split_codes(predicted_codes)

        totals["loss"] += float(F.nll_loss(logits, target, reduction="sum"))
        totals["joint_top1"] += int((predicted_codes == target).sum())
        totals["joint_top5"] += int((logits.topk(min(5, logits.shape[-1]), -1).indices == target[:, None]).any(-1).sum())
        totals["geometry_top1"] += int((torch.logsumexp(joint, -1).argmax(-1) == target_geometry).sum())
        totals["coordination_given_geometry_top1"] += int(
            (joint[torch.arange(size, device=device), target_geometry].argmax(-1) == target_coordination).sum()
        )

        decoded_logits, decoded_length_logits = tokenizer.decode_outputs(
            patch, distance, tokenizer.geometry_codebook(predicted_geometry),
            tokenizer.coordination_codebook(predicted_coordination), dynamic, state,
        )
        predicted_actions = decoded_logits.argmax(-1)
        predicted_lengths = decoded_length_logits.argmax(-1) + 1
        expert_mask = torch.arange(actions.shape[1], device=device)[None] < lengths[:, None]
        action_matches = predicted_actions == actions
        totals["first_action_accuracy"] += int(action_matches[:, 0].sum())
        totals["action_accuracy"] += int((action_matches & expert_mask).sum())
        action_total += int(expert_mask.sum())
        totals["length_accuracy"] += int((predicted_lengths == lengths).sum())
        totals["exact_action_sequence"] += int(
            ((predicted_lengths == lengths) & (action_matches | ~expert_mask).all(-1)).sum()
        )
        predicted_mask = torch.arange(actions.shape[1], device=device)[None] < predicted_lengths[:, None]
        predicted_endpoint = (deltas[predicted_actions] * predicted_mask[..., None]).sum(1)
        expert_endpoint = (deltas[actions] * expert_mask[..., None]).sum(1)
        totals["endpoint_accuracy"] += int((predicted_endpoint == expert_endpoint).all(-1).sum())
        total += size
    result = {name: value / max(total, 1) for name, value in totals.items()}
    result["action_accuracy"] = totals["action_accuracy"] / max(action_total, 1)
    return result


def train_dynamic_policy(
    tokenizer: DynamicDualVQVAE, data_dir: Path, run_dir: Path, method: str, data_cfg: dict,
    cfg: dict, device: torch.device, seed: int, source_method: str = "event",
):
    seed_everything(seed + 1)
    segments = {split: SegmentDataset(data_dir / f"segments_{source_method}_{split}.jsonl", int(data_cfg["max_segment_len"])) for split in ("train", "val", "test")}
    datasets = {
        split: DynamicPolicyDataset(
            data, _labels(tokenizer, data, cfg, device),
            int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
        for split, data in segments.items()
    }
    loaders = {split: _loader(data, cfg, device, split == "train") for split, data in datasets.items()}
    checkpoint = run_dir / "models" / f"policy_{method}.pt"
    training_checkpoint = run_dir / "models" / f"policy_{method}_training.pt"
    metrics = run_dir / "metrics" / f"policy_{method}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metrics.parent.mkdir(parents=True, exist_ok=True)

    model = policy_from_tokenizer(tokenizer, float(cfg.get("dropout", .1))).to(device)
    history, best, stale, start_epoch = [], math.inf, 0, 1
    resume = bool(cfg.get("resume", True))
    training_state = None
    if resume and training_checkpoint.exists():
        training_state = torch.load(training_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(training_state["state_dict"])
        history = list(training_state.get("history", []))
        best = float(training_state.get("best_val_loss", math.inf))
        stale = int(training_state.get("stale_epochs", 0))
        start_epoch = int(training_state["epoch"]) + 1
    elif resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"])
        if metrics.exists():
            previous = json.loads(metrics.read_text(encoding="utf-8"))
            history = list(previous.get("history", []))
            best = float(previous.get("best_val_loss", math.inf))
            start_epoch = max((int(row["epoch"]) for row in history), default=0) + 1
    for row in history:
        row.pop("val_samples", None)
        if "val_top1" in row:
            row["val_joint_top1"] = row.pop("val_top1")

    learning_rate = float(cfg.get("learning_rate", 3e-4))
    if start_epoch > 1:
        learning_rate = float(cfg.get("resume_learning_rate", learning_rate))
    backbone_lr = learning_rate * float(cfg.get("backbone_lr_scale", .1))
    backbone = list(model.shared_context.parameters()); backbone_ids = {id(p) for p in backbone}
    heads = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": backbone_lr}, {"params": heads, "lr": learning_rate}])
    if training_state is not None and "optimizer_state_dict" in training_state:
        optimizer.load_state_dict(training_state["optimizer_state_dict"])
    patience = int(cfg.get("early_stopping_patience", 6))
    min_delta = float(cfg.get("early_stopping_min_delta", 0.001))
    max_epochs = int(cfg.get("epochs", 30))
    for epoch in range(start_epoch, max_epochs + 1):
        model.train(); total = seen = 0
        for batch in tqdm(loaders["train"], desc=f"dual policy {epoch}", leave=False):
            patch, dynamic, distance, goal, target, actions = _to(
                batch, device, "patch", "dynamic", "distance", "goal_delta", "token", "actions"
            )
            sequence = batch["context_sequence"].to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            burn_in = int(batch["burn_in"][0])
            logits, state, interrupt = model(
                patch, goal, dynamic, distance, context_sequence=sequence, burn_in=burn_in, return_state=True
            )
            loss = F.cross_entropy(logits, target)
            interrupt_target = (actions[:, 0] == 0).to(interrupt.dtype)
            interrupt_loss = F.binary_cross_entropy_with_logits(interrupt, interrupt_target)
            with torch.no_grad():
                reference_state = tokenizer.shared_context.unroll(sequence, burn_in=burn_in)
            anchor = F.mse_loss(state, reference_state)
            objective = (
                loss + float(cfg.get("context_anchor_weight", .01)) * anchor
                + float(cfg.get("interrupt_weight", .1)) * interrupt_loss
            )
            objective.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            total += float(loss.detach()) * len(target); seen += len(target)
        validation = dynamic_policy_metrics(model, tokenizer, loaders["val"], device)
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **{f"val_{k}": v for k, v in validation.items()}}
        history.append(row); print(json.dumps(row))
        if validation["loss"] < best - min_delta:
            best, stale = validation["loss"], 0
            torch.save(model.checkpoint(), checkpoint)
        else:
            stale += 1
        torch.save({
            "state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch, "best_val_loss": best, "stale_epochs": stale, "history": history,
        }, training_checkpoint)
        partial = {"method": method, "architecture": "dynamic_dual_recurrent", "best_val_loss": best,
                   "completed_epochs": epoch, "history": history}
        metrics.write_text(json.dumps(partial, indent=2), encoding="utf-8")
        if patience > 0 and stale >= patience:
            print(json.dumps({"early_stop": True, "epoch": epoch, "best_val_loss": best}))
            break
    if not checkpoint.exists():
        torch.save(model.checkpoint(), checkpoint)
        best = dynamic_policy_metrics(model, tokenizer, loaders["val"], device)["loss"]
    from .dynamic_models import load_dynamic_policy
    model = load_dynamic_policy(str(checkpoint), device)
    result = {"method": method, "architecture": "dynamic_dual_recurrent", "best_val_loss": best,
              "completed_epochs": history[-1]["epoch"] if history else 0,
              "test_samples": len(datasets["test"]),
              "test": dynamic_policy_metrics(model, tokenizer, loaders["test"], device), "history": history}
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
