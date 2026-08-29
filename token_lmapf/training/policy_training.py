from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..data.datasets import PersistentPolicyDataset, PersistentRandomSampler, SegmentDataset, _persistent_stop_pos_weight,persistent_policy_collate

from ..models.policy_models import (
    PolicyRLConfig,
    PolicyRLToken,
)
from ..models.tokenizer_models import ConditionalAutoencoder
from ..core.constants import ACTION_TO_DELTA
from ..core.geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch
from .runtime import seed_everything


def _to(batch: dict, device: torch.device, *names: str):
    return [batch[name].to(device, non_blocking=device.type == "cuda") for name in names]

def _offline_policy_objective(
    model: PolicyRLToken,
    states: torch.Tensor,
    spatial: torch.Tensor,
    reference_states: torch.Tensor,
    segment_starts: torch.Tensor,
    expert_latents: torch.Tensor,
    stop_labels: torch.Tensor,
    stop_valid: torch.Tensor,
    active_latents: torch.Tensor,
    normalized_ages: torch.Tensor,
    *,
    stop_pos_weight: float,
    stop_weight: float = 0.5,
    context_anchor_weight: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Pure offline train-policy loss; intentionally has no action input."""
    start_rows = torch.nonzero(segment_starts)
    start_states = states[start_rows[:, 0], start_rows[:, 1]]
    start_spatial = spatial[start_rows[:, 0], start_rows[:, 1]]
    predicted_latents = model.issue_latent(start_states, start_spatial)
    targets = expert_latents[segment_starts]
    latent_mse = F.mse_loss(predicted_latents, targets)
    stop_logits = model.termination_logits(states, active_latents, normalized_ages)
    stop_loss = F.binary_cross_entropy_with_logits(
        stop_logits[stop_valid], stop_labels[stop_valid],
        pos_weight=torch.tensor(float(stop_pos_weight), device=states.device),
    )
    context_anchor = F.mse_loss(states, reference_states)
    return {
        "loss": latent_mse + float(stop_weight) * stop_loss
        + float(context_anchor_weight) * context_anchor,
        "latent_mse": latent_mse,
        "stop_loss": stop_loss,
        "context_anchor": context_anchor,
    }


def _expert_policy_lifecycle(
    expert_latents: torch.Tensor,
    segment_starts: torch.Tensor,
    token_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the pre-issuance latent and age seen by PolicyRLToken termination."""
    batch, ticks, latent_dim = expert_latents.shape
    active = expert_latents.new_zeros(batch, latent_dim)
    age = torch.zeros(batch, device=expert_latents.device, dtype=torch.long)
    active_history = []
    age_history = []
    for tick in range(ticks):
        active_history.append(active)
        age_history.append(age.float().clamp_max(int(token_cap)) / float(token_cap))
        issuing = segment_starts[:, tick]
        active = torch.where(issuing[:, None], expert_latents[:, tick], active)
        age = torch.where(issuing, torch.zeros_like(age), age) + 1
    return torch.stack(active_history, 1), torch.stack(age_history, 1)


@torch.no_grad()
def _persistent_expert_latents(
    tokenizer: ConditionalAutoencoder,
    dataset: PersistentPolicyDataset,
    batch_size: int,
    device: torch.device,
    *,
    desc: str | None = None,
) -> torch.Tensor:
    """Encode each complete expert segment into one deterministic latent."""
    tokenizer.eval()
    steps = dataset.raw_item(0)["frames"].shape[0]
    latents = torch.zeros(len(dataset), steps, tokenizer.config.latent_dim)
    starts = range(0, len(dataset), int(batch_size))
    if desc is not None:
        starts = tqdm(starts, total=math.ceil(len(dataset) / int(batch_size)), desc=desc, leave=False)
    for lo in starts:
        indices = range(lo, min(lo + int(batch_size), len(dataset)))
        items = [dataset.raw_item(index) for index in indices]
        frames = torch.stack([item["frames"] for item in items]).to(device)
        actions = torch.stack([item["segment_actions"] for item in items]).to(device)
        lengths = torch.stack([item["segment_lengths"] for item in items]).to(device)
        _, states, spatial = tokenizer.shared_context.unroll(
            frames, return_states=True, return_spatial=True,
        )
        starts = torch.nonzero(lengths > 0)
        batch_latents = torch.zeros(len(indices), steps, tokenizer.config.latent_dim, device=device)
        if len(starts):
            context = states[starts[:, 0], starts[:, 1]]
            decision_spatial = spatial[starts[:, 0], starts[:, 1]]
            segment_actions = actions[starts[:, 0], starts[:, 1]]
            segment_lengths = lengths[starts[:, 0], starts[:, 1]]
            latent = tokenizer.intent_encoder(
                context, decision_spatial, segment_actions, segment_lengths,
            )
            batch_latents[starts[:, 0], starts[:, 1]] = latent
        latents[lo : lo + len(indices)] = batch_latents.cpu()
    return latents


def _frozen_decoder_trajectory(
    tokenizer: ConditionalAutoencoder,
    frames: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deployment-side decoder spatial features and persistent GRU-L states."""
    batch, ticks = frames.shape[:2]
    with torch.no_grad():
        flat_spatial = tokenizer.shared_context.backbone(
            frames.reshape(batch * ticks, *frames.shape[2:])
        )
        spatial = flat_spatial.reshape(batch, ticks, *flat_spatial.shape[1:])
        pooled = spatial.mean(dim=(3, 4))
        state = torch.zeros(
            batch, tokenizer.config.hidden_dim, device=frames.device, dtype=pooled.dtype,
        )
        states = []
        for tick in range(ticks):
            state = tokenizer.shared_context.gru(pooled[:, tick], state)
            states.append(state)
    return spatial, torch.stack(states, 1)


def _persistent_behavior_logits(
    tokenizer: ConditionalAutoencoder,
    decoder_spatial: torch.Tensor,
    decoder_states: torch.Tensor,
    latents: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode all expert segments through the exact frozen deployment-side path."""
    start_rows = torch.nonzero(starts)
    if not len(start_rows):
        raise ValueError("persistent policy batch contains no expert segment")
    segment_lengths = lengths[start_rows[:, 0], start_rows[:, 1]]
    max_length = int(segment_lengths.max())
    offsets = torch.arange(max_length, device=latents.device)
    segment_ticks = (start_rows[:, 1, None] + offsets[None]).clamp_max(
        decoder_states.shape[1] - 1
    )
    batch_rows = start_rows[:, 0, None].expand_as(segment_ticks)
    selected_spatial = decoder_spatial[batch_rows, segment_ticks]
    selected_states = decoder_states[batch_rows, segment_ticks]
    segment_latents = latents[start_rows[:, 0], start_rows[:, 1]]
    expanded_latents = segment_latents[:, None].expand(-1, max_length, -1)
    logits = tokenizer.latent_decoder(
        selected_spatial.flatten(0, 1),
        selected_states.flatten(0, 1),
        expanded_latents.flatten(0, 1),
    ).reshape(len(start_rows), max_length, -1)
    mask = offsets[None] < segment_lengths[:, None]
    return logits, start_rows, segment_lengths, mask


def _persistent_policy_metrics(
    model: PolicyRLToken,
    tokenizer: ConditionalAutoencoder,
    dataset: PersistentPolicyDataset,
    loader: DataLoader,
    device: torch.device,
    *,
    stop_pos_weight: float,
    stop_threshold: float = 0.5,
    stop_selection_weight: float = 0.1,
    desc: str | None = None,
) -> dict[str, float]:
    """Evaluate deterministic latent regression and decoded behavior."""
    model.eval(); tokenizer.eval()
    latent_mse_sum = latent_cos_sum = latent_norm_sum = 0.0
    segment_count = action_total = action_correct = first_correct = exact = endpoint_correct = 0
    stop_loss_sum = stop_total = stop_correct = stop_tp = stop_fp = stop_fn = 0
    predicted_durations: list[int] = []
    expert_durations: list[int] = []
    deltas = torch.tensor([ACTION_TO_DELTA[i] for i in range(len(ACTION_TO_DELTA))], device=device)
    with torch.no_grad():
        batches = tqdm(loader, total=len(loader), desc=desc, leave=False) if desc is not None else loader
        for batch in batches:
            frames = batch["frames"].to(device, non_blocking=device.type == "cuda")
            actions = batch["segment_actions"].to(device, non_blocking=device.type == "cuda")
            lengths = batch["segment_lengths"].to(device, non_blocking=device.type == "cuda")
            starts = batch["segment_starts"].to(device, non_blocking=device.type == "cuda")
            stop_labels = batch["stop_labels"].to(device, non_blocking=device.type == "cuda")
            stop_valid = batch["stop_valid"].to(device, non_blocking=device.type == "cuda")
            if dataset.expert_latents is None:
                raise ValueError("expert deterministic latents were not prepared")
            expert_latents = dataset.expert_latents[batch["index"]].to(
                device, non_blocking=device.type == "cuda"
            )
            states, spatial = model.unroll_policy(frames)
            policy_latents = model.issue_latent(
                states.reshape(-1, states.shape[-1]),
                spatial.reshape(-1, *spatial.shape[2:]),
            ).view(*states.shape[:2], -1)
            decoder_spatial, decoder_states = _frozen_decoder_trajectory(tokenizer, frames)
            start_rows = torch.nonzero(starts)
            policy_latent = policy_latents[start_rows[:, 0], start_rows[:, 1]]
            expert_latent = expert_latents[start_rows[:, 0], start_rows[:, 1]]
            latent_mse_sum += float((policy_latent - expert_latent).square().mean(-1).sum())
            latent_cos_sum += float(F.cosine_similarity(policy_latent, expert_latent, dim=-1).sum())
            latent_norm_sum += float(policy_latent.norm(dim=-1).sum())
            segment_count += int(len(start_rows))
            logits, start_rows, segment_lengths, mask = _persistent_behavior_logits(
                tokenizer, decoder_spatial, decoder_states,
                policy_latents, starts, lengths,
            )
            max_length = logits.shape[1]
            offsets = torch.arange(max_length, device=device)
            predicted_actions = logits.argmax(-1)
            expert_actions = actions[start_rows[:, 0], start_rows[:, 1], :max_length]
            matches = predicted_actions == expert_actions
            first_correct += int(matches[:, 0].sum())
            action_correct += int((matches & mask).sum())
            action_total += int(mask.sum())
            exact += int((matches | ~mask).all(-1).sum())
            predicted_endpoint = (deltas[predicted_actions] * mask[..., None]).sum(1)
            expert_endpoint = (deltas[expert_actions] * mask[..., None]).sum(1)
            endpoint_correct += int((predicted_endpoint == expert_endpoint).all(-1).sum())
            expert_durations.extend(segment_lengths.cpu().tolist())
            active_latents, normalized_ages = _expert_policy_lifecycle(
                expert_latents, starts, model.policy_rl_config.token_cap,
            )
            stop_logits = model.termination_logits(
                states, active_latents, normalized_ages,
            )
            valid_logits = stop_logits[stop_valid]
            valid_labels = stop_labels[stop_valid]
            pos_weight = torch.tensor(float(stop_pos_weight), device=device)
            stop_loss_sum += float(F.binary_cross_entropy_with_logits(
                valid_logits, valid_labels, pos_weight=pos_weight, reduction="sum",
            ))
            hard = torch.sigmoid(valid_logits) >= float(stop_threshold)
            target = valid_labels > 0.5
            stop_total += int(target.numel())
            stop_correct += int((hard == target).sum())
            stop_tp += int((hard & target).sum())
            stop_fp += int((hard & ~target).sum())
            stop_fn += int((~hard & target).sum())
            predicted_stops = (
                torch.sigmoid(stop_logits) >= float(stop_threshold)
            ).cpu().numpy()
            for batch_index in range(frames.shape[0]):
                duration = 0
                for tick in range(frames.shape[1]):
                    if tick > 0 and bool(predicted_stops[batch_index, tick]):
                        if duration:
                            predicted_durations.append(duration)
                        duration = 0
                    duration += 1
                if duration:
                    predicted_durations.append(duration)
    latent_mse = latent_mse_sum / max(segment_count, 1)
    precision = stop_tp / max(stop_tp + stop_fp, 1)
    recall = stop_tp / max(stop_tp + stop_fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    true_negative = stop_total - stop_tp - stop_fp - stop_fn
    specificity = true_negative / max(true_negative + stop_fp, 1)
    stop_bce = stop_loss_sum / max(stop_total, 1)
    return {
        "latent_mse": latent_mse,
        "latent_cosine": latent_cos_sum / max(segment_count, 1),
        "latent_norm": latent_norm_sum / max(segment_count, 1),
        "action_accuracy": action_correct / max(action_total, 1),
        "exact_segment_accuracy": exact / max(segment_count, 1),
        "first_action_accuracy": first_correct / max(segment_count, 1),
        "endpoint_accuracy": endpoint_correct / max(segment_count, 1),
        "stop_bce": stop_bce,
        "stop_accuracy": stop_correct / max(stop_total, 1),
        "stop_precision": precision,
        "stop_recall": recall,
        "stop_f1": f1,
        "stop_balanced_accuracy": 0.5 * (recall + specificity),
        "stop_predicted_positive_rate": (stop_tp + stop_fp) / max(stop_total, 1),
        "stop_target_positive_rate": (stop_tp + stop_fn) / max(stop_total, 1),
        "predicted_mean_duration": sum(predicted_durations) / max(len(predicted_durations), 1),
        "expert_mean_duration": sum(expert_durations) / max(len(expert_durations), 1),
        "selection_loss": latent_mse + float(stop_selection_weight) * stop_bce,
    }


def train_policy(
    tokenizer: ConditionalAutoencoder, data_dir: Path, run_dir: Path, method: str, data_cfg: dict,
    cfg: dict, policy_rl_cfg: dict, device: torch.device, seed: int, source_method: str = "event",
    init_from: Path | None = None, output_path: Path | None = None,
):
    """Train policy on full expert episodes with deployment-matched hidden state."""
    seed_everything(seed + 1, initialize_cuda=False)
    checkpoint = output_path or (run_dir / "models" / f"policy_{method}.pt")
    segments = {
        split: SegmentDataset(
            data_dir / f"segments_{source_method}_{split}.jsonl",
            int(data_cfg["max_segment_len"]),
        )
        for split in ("train", "val", "test")
    }
    datasets = {split: PersistentPolicyDataset(data) for split, data in segments.items()}
    batch_size = int(cfg["batch_size"])
    if batch_size <= 0:
        raise ValueError("policy.batch_size must be positive")
    worker_count = max(0, int(cfg.get("num_workers", 0)))
    prefetch_factor = max(1, int(cfg.get("prefetch_factor", 2)))
    train_sampler = PersistentRandomSampler(datasets["train"], seed + 1)
    loader_kwargs = {
        "batch_size": batch_size,
        "sampler": train_sampler,
        "num_workers": worker_count,
        "pin_memory": False,
        "persistent_workers": worker_count > 0,
        "collate_fn": persistent_policy_collate,
    }
    if worker_count > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
    train_loader = DataLoader(datasets["train"], **loader_kwargs)
    evaluation_loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": worker_count,
        "pin_memory": False,
        "persistent_workers": worker_count > 0,
        "collate_fn": persistent_policy_collate,
    }
    if worker_count > 0:
        evaluation_loader_kwargs["prefetch_factor"] = prefetch_factor
    validation_loader = DataLoader(datasets["val"], **evaluation_loader_kwargs)
    test_loader = DataLoader(datasets["test"], **evaluation_loader_kwargs)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 1)
        torch.backends.cudnn.benchmark = True
    tokenizer.to(device)
    for split, dataset in datasets.items():
        expert_latents = _persistent_expert_latents(
            tokenizer, dataset, batch_size, device,
            desc=f"prepare policy {split} latents",
        )
        dataset.set_expert_latents(expert_latents)
    metrics = run_dir / "metrics" / f"policy_{method}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metrics.parent.mkdir(parents=True, exist_ok=True)

    model = PolicyRLToken(tokenizer, PolicyRLConfig(
        latent_std_min=float(policy_rl_cfg["latent_std_min"]),
        latent_std_init=float(policy_rl_cfg["latent_std_init"]),
        latent_std_max=float(policy_rl_cfg["latent_std_max"]),
        token_cap=int(policy_rl_cfg["token_cap"]),
    )).to(device)
    if init_from is not None:
        from ..models.policy_models import load_policy_rl_checkpoint
        resumed, _ = load_policy_rl_checkpoint(str(init_from), device, load_twin=False)
        model.load_state_dict(resumed.state_dict(), strict=True)
    history: list[dict] = []
    best = math.inf
    stale = 0
    learning_rate = float(cfg.get("learning_rate", 3e-4))
    backbone_lr = learning_rate * float(cfg.get("backbone_lr_scale", 0.1))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    backbone = [*model.policy_backbone.parameters(), *model.gru_h.parameters()]
    heads = [
        *model.policy_planner.parameters(), *model.latent_head.parameters(),
        *model.policy_termination_head.parameters(),
    ]
    for parameter in [*backbone, *heads]:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": backbone_lr},
        {"params": heads, "lr": learning_rate},
    ])
    stop_weight = float(cfg.get("stop_weight", 0.5))
    stop_threshold = float(cfg.get("stop_threshold", 0.5))
    if not 0.0 < stop_threshold < 1.0:
        raise ValueError("policy.stop_threshold must be between 0 and 1")
    configured_stop_pos_weight = cfg.get("stop_pos_weight", "auto")
    stop_pos_weight = (
        _persistent_stop_pos_weight(datasets["train"])
        if str(configured_stop_pos_weight).lower() == "auto"
        else float(configured_stop_pos_weight)
    )
    context_anchor_weight = float(cfg.get("context_anchor_weight", 0.01))
    stop_selection_weight = float(cfg.get("stop_selection_weight", 0.1))
    patience = int(cfg.get("early_stopping_patience", 6))
    min_delta = float(cfg.get("early_stopping_min_delta", 0.001))
    max_epochs = int(cfg.get("epochs", 30))
    tokenizer.eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)

    for epoch in range(1, max_epochs + 1):
        model.train()
        total = seen = 0
        train_sampler.set_epoch(epoch)
        progress = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"train policy {epoch}/{max_epochs}",
            leave=False,
        )
        for batch in progress:
            frames = batch["frames"].to(device, non_blocking=device.type == "cuda")
            indices = batch["index"]
            assert datasets["train"].expert_latents is not None
            expert_latents = datasets["train"].expert_latents[indices].to(
                device, non_blocking=device.type == "cuda"
            )
            starts = batch["segment_starts"].to(device, non_blocking=device.type == "cuda")
            stop_labels = batch["stop_labels"].to(device, non_blocking=device.type == "cuda")
            stop_valid = batch["stop_valid"].to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            states, spatial = model.unroll_policy(frames)
            with torch.no_grad():
                _, reference_states = tokenizer.shared_context.unroll(frames, return_states=True)
            active_latents, normalized_ages = _expert_policy_lifecycle(
                expert_latents, starts, model.policy_rl_config.token_cap,
            )
            losses = _offline_policy_objective(
                model, states, spatial, reference_states, starts, expert_latents,
                stop_labels, stop_valid, active_latents, normalized_ages,
                stop_pos_weight=stop_pos_weight,
                stop_weight=stop_weight, context_anchor_weight=context_anchor_weight,
            )
            objective = losses["loss"]
            objective.backward()
            nn.utils.clip_grad_norm_(
                [*backbone, *heads], float(cfg["max_grad_norm"]),
            )
            optimizer.step()
            total += float(objective.detach()) * frames.shape[0]
            seen += frames.shape[0]
            progress.set_postfix(objective=f"{total / max(seen, 1):.4f}")

        validation = _persistent_policy_metrics(
            model, tokenizer, datasets["val"], validation_loader, device,
            stop_pos_weight=stop_pos_weight,
            stop_threshold=stop_threshold,
            stop_selection_weight=stop_selection_weight,
            desc=f"validate policy {epoch}/{max_epochs}",
        )
        row = {
            "epoch": epoch,
            "train_objective": total / max(seen, 1),
            **{f"val_{key}": value for key, value in validation.items()},
        }
        history.append(row)
        print(json.dumps({
            "stage": "train_policy", "epoch": epoch,
            "train_objective": row["train_objective"],
            "val_selection_loss": row["val_selection_loss"],
            "val_latent_mse": row["val_latent_mse"],
            "val_latent_cosine": row["val_latent_cosine"],
            "val_latent_norm": row["val_latent_norm"],
            "val_action_accuracy": row["val_action_accuracy"],
            "val_exact_segment_accuracy": row["val_exact_segment_accuracy"],
            "val_stop_bce": row["val_stop_bce"],
            "val_stop_f1": row["val_stop_f1"],
            "val_stop_balanced_accuracy": row["val_stop_balanced_accuracy"],
            "val_predicted_mean_duration": row["val_predicted_mean_duration"],
            "val_expert_mean_duration": row["val_expert_mean_duration"],
            "stop_pos_weight": stop_pos_weight,
            "stop_threshold": stop_threshold,
        }))
        if validation["selection_loss"] < best - min_delta:
            best = validation["selection_loss"]
            stale = 0
            payload = model.checkpoint()
            payload["twin_state_dict"] = tokenizer.state_dict()
            torch.save(payload, checkpoint)
        else:
            stale += 1
        partial = {
            "method": method,
            "architecture": "deterministic_spatial_online_dual",
            "best_selection_loss": best,
            "completed_epochs": epoch,
            "history": history,
        }
        metrics.write_text(json.dumps(partial, indent=2), encoding="utf-8")
        if patience > 0 and stale >= patience:
            print(json.dumps({
                "stage": "train_policy",
                "early_stop": True,
                "epoch": epoch,
                "best_selection_loss": best,
            }))
            break

    if not checkpoint.exists():
        payload = model.checkpoint()
        payload["twin_state_dict"] = tokenizer.state_dict()
        torch.save(payload, checkpoint)
    from ..models.policy_models import load_policy_rl_checkpoint
    model, _ = load_policy_rl_checkpoint(str(checkpoint), device, load_twin=False)
    test = _persistent_policy_metrics(
        model, tokenizer, datasets["test"], test_loader, device,
        stop_pos_weight=stop_pos_weight,
        stop_threshold=stop_threshold,
        stop_selection_weight=stop_selection_weight,
        desc="test policy",
    )
    result = {
        "method": method,
        "architecture": "deterministic_spatial_online_dual",
        "best_selection_loss": best,
        "stop_pos_weight": stop_pos_weight,
        "completed_epochs": history[-1]["epoch"] if history else 0,
        "test_agent_episodes": len(datasets["test"]),
        "test": test,
        "history": history,
    }
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
