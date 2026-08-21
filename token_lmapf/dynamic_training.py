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


def _progress(iterable, cfg: dict, desc: str):
    return tqdm(iterable, desc=desc, leave=False) if bool(cfg.get("progress", True)) else iterable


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

        def build_frame(tick: int) -> torch.Tensor:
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
            return torch.from_numpy(np.stack((patch, dynamic, guidance)).astype(np.float32))

        decision_frames = self.segments.decision_frames()
        frames = []
        stop_labels = []
        for source_time in range(now - self.burn_in - self.recurrence + 1, now + 1):
            tick = max(0, source_time)
            frames.append(build_frame(tick))
            # The stop label is the decision-frame flag: 1 iff the focal agent
            # starts a segment at this tick. Every tick carries a label (the
            # pre-segment ticks belong to the previous segment -> 0).
            stop_labels.append(float((episode, focal, tick) in decision_frames))
        item["context_sequence"] = torch.stack(frames)
        item["stop_labels"] = torch.tensor(stop_labels, dtype=torch.float32)
        item["burn_in"] = torch.tensor(self.burn_in, dtype=torch.long)
        # Stepwise decode frames: the per-tick observed frames now..now+max_len-1
        # (one per decode step, real expert observations like the online path).
        item["decode_frames"] = torch.stack([build_frame(now + step) for step in range(self.segments.max_len)])
        return item


def _tokenizer_config(data_cfg: dict, cfg: dict) -> DynamicTokenizerConfig:
    return DynamicTokenizerConfig(
        hidden_dim=int(cfg.get("hidden_dim", 256)), max_len=int(data_cfg["max_segment_len"]),
        reconstruction_weight=float(cfg.get("reconstruction_weight", 1.0)),
        token_margin_weight=float(cfg.get("token_margin_weight", .5)), token_margin=float(cfg.get("token_margin", .25)),
        kl_weight=float(cfg.get("kl_weight", .01)), decoder_heads=int(cfg.get("decoder_heads", 4)),
        decoder_layers=int(cfg.get("decoder_layers", 2)),
        decoder_feedforward_dim=int(cfg.get("decoder_feedforward_dim", 512)),
        decoder_dropout=float(cfg.get("decoder_dropout", .1)),
        cvae_latent_dim=int(cfg.get("cvae_latent_dim", 32)),
        cvae_action_embedding_dim=int(cfg.get("cvae_action_embedding_dim", 32)),
        cvae_encoder_layers=int(cfg.get("cvae_encoder_layers", 2)),
    )


def _tokenizer_step(model: DynamicDualVQVAE, batch: dict, device: torch.device):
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
def dynamic_tokenizer_metrics(model: DynamicDualVQVAE, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    samples = tokens = correct = exact = 0
    negative_changed = 0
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
        negative_changed += int((output["negative_logits"].argmax(-1) != predicted).any(1).sum())
        samples += size
    result = {"loss": sums["loss"] / max(samples, 1), "true_vs_swap_gap": sums["true_vs_swap_gap"] / max(samples, 1)}
    result.update({
        "token_accuracy": correct / max(tokens, 1), "exact_reconstruction": exact / max(samples, 1),
        "negative_latent_action_disagreement": negative_changed / max(samples, 1),
    })
    return result


def train_dynamic_tokenizer(
    data_dir: Path, run_dir: Path, method: str, data_cfg: dict, cfg: dict,
    device: torch.device, seed: int, init_from: Path | None = None,
):
    seed_everything(seed)
    raw_datasets = {
        split: SegmentDataset(data_dir / f"segments_{method}_{split}.jsonl", int(data_cfg["max_segment_len"]))
        for split in ("train", "val", "test")
    }
    datasets = {
        split: RecurrentContextDataset(
            data, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
        for split, data in raw_datasets.items()
    }
    loaders = {split: _loader(data, cfg, device, split == "train") for split, data in datasets.items()}
    model = DynamicDualVQVAE(_tokenizer_config(data_cfg, cfg)).to(device)
    if init_from is not None:
        # Warm start from a previous checkpoint: the architecture is
        # identical, only the decode-conditioning input distribution changes.
        checkpoint = torch.load(str(init_from), map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
        if missing or unexpected:
            raise ValueError(f"warm-start checkpoint mismatch: missing={missing}, unexpected={unexpected}")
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
        history.append(row)
        print(json.dumps({
            "stage": "train_tokenizer", "epoch": epoch,
            "train_loss": row["train_loss"],
            "val_loss": row["val_loss"],
            "val_token_accuracy": row.get("val_token_accuracy", 0.0),
            "val_exact_reconstruction": row.get("val_exact_reconstruction", 0.0),
        }))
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
    dataset = RecurrentContextDataset(
            segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
    metrics = dynamic_tokenizer_metrics(model, _loader(dataset, cfg, device, False), device)
    path = run_dir / "metrics" / f"tokenizer_{method}_recheck.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"method": method, "checkpoint": str(checkpoint_path), "test": metrics}, indent=2), encoding="utf-8")
    return metrics


class DynamicPolicyDataset(torch.utils.data.Dataset):
    def __init__(self, segments: SegmentDataset, latents: torch.Tensor, burn_in: int, recurrence: int):
        self.segments, self.latents = segments, latents.cpu()
        self.context = RecurrentContextDataset(segments, burn_in, recurrence)
    def __len__(self): return len(self.segments)
    def __getitem__(self, index):
        item = self.context[index]; item["latent"] = self.latents[index]; return item


@torch.no_grad()
def _expert_latents(
    tokenizer: DynamicDualVQVAE, segments: SegmentDataset, cfg: dict,
    device: torch.device, desc: str = "latents",
):
    output = []
    recurrent = RecurrentContextDataset(
            segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
    for batch in _progress(_loader(recurrent, cfg, device, False), cfg, desc):
        patch, dynamic, distance, actions, lengths = _to(batch, device, "patch", "dynamic", "distance", "actions", "length")
        mean, _, _, _ = tokenizer.encode(
            patch, distance, actions, lengths, dynamic,
            context_sequence=batch["context_sequence"].to(device), burn_in=int(batch["burn_in"][0]),
        )
        output.append(mean.cpu())
    return torch.cat(output)


@torch.no_grad()
def dynamic_policy_metrics(
    model: RecurrentDualTokenPolicy, tokenizer: DynamicDualVQVAE,
    loader: DataLoader, device: torch.device,
):
    model.eval(); tokenizer.eval()
    totals = {name: 0.0 for name in (
        "loss", "latent_mse", "latent_cosine", "first_action_accuracy",
        "action_accuracy", "exact_action_sequence", "endpoint_accuracy", "stop_accuracy",
    )}
    total = action_total = stop_total = 0
    stop_predicted_positive = stop_target_positive = 0
    deltas = torch.tensor([ACTION_TO_DELTA[i] for i in range(len(ACTION_TO_DELTA))], device=device)
    for batch in loader:
        patch, dynamic, distance, goal, target, actions, lengths = _to(
            batch, device, "patch", "dynamic", "distance", "goal_delta", "latent", "actions", "length"
        )
        sequence = batch["context_sequence"].to(device, non_blocking=device.type == "cuda")
        burn_in = int(batch["burn_in"][0])
        predicted_latent, _, _ = model(
            patch, goal, dynamic, distance, context_sequence=sequence, burn_in=burn_in, return_state=True,
        )
        size = len(target)
        mse = F.mse_loss(predicted_latent, target, reduction="none").mean(-1)
        cosine = F.cosine_similarity(predicted_latent, target, dim=-1)
        totals["loss"] += float(mse.sum())
        totals["latent_mse"] += float(mse.sum())
        totals["latent_cosine"] += float(cosine.sum())

        # Stepwise decode of the predicted latent under the policy's own states,
        # mirroring the online path: decode step s conditions on h(now+s).
        decode_frames = batch["decode_frames"].to(device, non_blocking=device.type == "cuda")
        _, states = model.shared_context.unroll(
            torch.cat((sequence, decode_frames[:, 1:]), 1), burn_in=burn_in, return_states=True
        )
        offset = sequence.shape[1] - 1
        decode_states = states[:, offset : offset + decode_frames.shape[1]]
        decoded_logits = tokenizer.decode_steps(
            decode_frames, decode_states, predicted_latent,
        )
        predicted_actions = decoded_logits.argmax(-1)
        expert_mask = torch.arange(actions.shape[1], device=device)[None] < lengths[:, None]
        action_matches = predicted_actions == actions
        totals["first_action_accuracy"] += int(action_matches[:, 0].sum())
        totals["action_accuracy"] += int((action_matches & expert_mask).sum())
        action_total += int(expert_mask.sum())
        totals["exact_action_sequence"] += int((action_matches | ~expert_mask).all(-1).sum())
        predicted_endpoint = (deltas[predicted_actions] * expert_mask[..., None]).sum(1)
        expert_endpoint = (deltas[actions] * expert_mask[..., None]).sum(1)
        totals["endpoint_accuracy"] += int((predicted_endpoint == expert_endpoint).all(-1).sum())

        # Stop head: every context tick carries a decision-frame label
        # (sigmoid(stop) > 0.5 iff the logit is positive).
        stop_logits = model.stop_head(states[:, : offset + 1]).squeeze(-1)
        stop_labels = batch["stop_labels"].to(device, non_blocking=device.type == "cuda")
        totals["stop_accuracy"] += int(((stop_logits > 0) == (stop_labels > 0.5)).sum())
        stop_predicted_positive += int((stop_logits > 0).sum())
        stop_target_positive += int((stop_labels > 0.5).sum())
        stop_total += stop_labels.numel()
        total += size
    result = {name: value / max(total, 1) for name, value in totals.items()}
    result["action_accuracy"] = totals["action_accuracy"] / max(action_total, 1)
    result["stop_accuracy"] = totals["stop_accuracy"] / max(stop_total, 1)
    result["stop_predicted_positive_rate"] = stop_predicted_positive / max(stop_total, 1)
    result["stop_target_positive_rate"] = stop_target_positive / max(stop_total, 1)
    return result


def train_dynamic_policy(
    tokenizer: DynamicDualVQVAE, data_dir: Path, run_dir: Path, method: str, data_cfg: dict,
    cfg: dict, device: torch.device, seed: int, source_method: str = "event",
):
    seed_everything(seed + 1)
    segments = {split: SegmentDataset(data_dir / f"segments_{source_method}_{split}.jsonl", int(data_cfg["max_segment_len"])) for split in ("train", "val", "test")}
    datasets = {
        split: DynamicPolicyDataset(
            data, _expert_latents(tokenizer, data, cfg, device, f"{method} latents {split}"),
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
            patch, dynamic, distance, goal, target = _to(
                batch, device, "patch", "dynamic", "distance", "goal_delta", "latent"
            )
            sequence = batch["context_sequence"].to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            burn_in = int(batch["burn_in"][0])
            predicted_latent, state, _ = model(
                patch, goal, dynamic, distance, context_sequence=sequence, burn_in=burn_in, return_state=True
            )
            loss = F.mse_loss(predicted_latent, target)
            # Stop head supervision: decision-frame flags over all context
            # ticks. Policy states retain gradients so termination can shape
            # GRU-H; only the frozen tokenizer reference remains isolated.
            _, states = model.shared_context.unroll(
                sequence, burn_in=burn_in, return_states=True,
            )
            with torch.no_grad():
                reference_state = tokenizer.shared_context.unroll(sequence, burn_in=burn_in)
            stop_labels = batch["stop_labels"].to(device, non_blocking=device.type == "cuda")
            stop_logits = model.stop_head(states).squeeze(-1)
            stop_loss = F.binary_cross_entropy_with_logits(
                stop_logits, stop_labels,
                pos_weight=torch.tensor(float(cfg.get("stop_pos_weight", 1.0)), device=stop_logits.device),
            )
            anchor = F.mse_loss(state, reference_state)
            objective = (
                loss + float(cfg.get("context_anchor_weight", .01)) * anchor
                + float(cfg.get("stop_weight", .1)) * stop_loss
            )
            objective.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            total += float(loss.detach()) * len(target); seen += len(target)
        validation = dynamic_policy_metrics(model, tokenizer, loaders["val"], device)
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **{f"val_{k}": v for k, v in validation.items()}}
        history.append(row)
        print(json.dumps({
            "stage": "policy_il", "epoch": epoch,
            "train_loss": row["train_loss"],
            "val_loss": row["val_loss"],
            "val_latent_cosine": row["val_latent_cosine"],
            "val_first_action_accuracy": row["val_first_action_accuracy"],
            "val_stop_accuracy": row.get("val_stop_accuracy", 0.0),
            "val_stop_predicted_positive_rate": row.get(
                "val_stop_predicted_positive_rate", 0.0,
            ),
            "val_stop_target_positive_rate": row.get(
                "val_stop_target_positive_rate", 0.0,
            ),
        }))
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
            print(json.dumps({"stage": "policy_il", "early_stop": True, "epoch": epoch, "best_val_loss": best}))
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


