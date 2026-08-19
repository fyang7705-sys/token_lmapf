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
        geometry_codebook_size=int(cfg.get("geometry_codebook_size", 48)),
        coordination_codebook_size=int(cfg.get("coordination_codebook_size", 16)),
        geometry_embedding_dim=int(cfg.get("geometry_embedding_dim", 32)),
        coordination_embedding_dim=int(cfg.get("coordination_embedding_dim", 24)),
        hidden_dim=int(cfg.get("hidden_dim", 256)), max_len=int(data_cfg["max_segment_len"]),
        commitment_beta=float(cfg.get("commitment_beta", .25)),
        reconstruction_weight=float(cfg.get("reconstruction_weight", 1.0)),
        diversity_weight=float(cfg.get("diversity_weight", .1)),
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
    samples = tokens = correct = exact = geometry_cycle_correct = coordination_cycle_correct = 0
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
        # codebook_usage: unique codes / codebook size per validation pass. If
        # either ratio stays below 0.6, raise reconstruction/token_margin
        # weights and retrain (codebook collapse guard).
        "codebook_usage": (geo.unique().numel() / model.config.geometry_codebook_size
                           + coord.unique().numel() / model.config.coordination_codebook_size) / 2,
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
    dataset = RecurrentContextDataset(
            segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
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
def _labels(
    tokenizer: DynamicDualVQVAE, segments: SegmentDataset, cfg: dict,
    device: torch.device, desc: str = "labels",
):
    output = []
    recurrent = RecurrentContextDataset(
            segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
    for batch in _progress(_loader(recurrent, cfg, device, False), cfg, desc):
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
        "action_accuracy", "exact_action_sequence", "endpoint_accuracy", "stop_accuracy",
    )}
    total = action_total = stop_total = 0
    deltas = torch.tensor([ACTION_TO_DELTA[i] for i in range(len(ACTION_TO_DELTA))], device=device)
    for batch in loader:
        patch, dynamic, distance, goal, target, actions, lengths = _to(
            batch, device, "patch", "dynamic", "distance", "goal_delta", "token", "actions", "length"
        )
        sequence = batch["context_sequence"].to(device, non_blocking=device.type == "cuda")
        burn_in = int(batch["burn_in"][0])
        logits, _, _ = model(
            patch, goal, dynamic, distance, context_sequence=sequence, burn_in=burn_in, return_state=True,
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

        # Stepwise decode of the predicted code under the policy's own states,
        # mirroring the online path: decode step s conditions on h(now+s).
        decode_frames = batch["decode_frames"].to(device, non_blocking=device.type == "cuda")
        _, states = model.shared_context.unroll(
            torch.cat((sequence, decode_frames[:, 1:]), 1), burn_in=burn_in, return_states=True
        )
        offset = sequence.shape[1] - 1
        decode_states = states[:, offset : offset + decode_frames.shape[1]]
        decoded_logits = tokenizer.decode_steps(
            decode_frames, decode_states,
            tokenizer.geometry_codebook(predicted_geometry),
            tokenizer.coordination_codebook(predicted_coordination),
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
        stop_total += stop_labels.numel()
        total += size
    result = {name: value / max(total, 1) for name, value in totals.items()}
    result["action_accuracy"] = totals["action_accuracy"] / max(action_total, 1)
    result["stop_accuracy"] = totals["stop_accuracy"] / max(stop_total, 1)
    return result


def train_dynamic_policy(
    tokenizer: DynamicDualVQVAE, data_dir: Path, run_dir: Path, method: str, data_cfg: dict,
    cfg: dict, device: torch.device, seed: int, source_method: str = "event",
):
    seed_everything(seed + 1)
    segments = {split: SegmentDataset(data_dir / f"segments_{source_method}_{split}.jsonl", int(data_cfg["max_segment_len"])) for split in ("train", "val", "test")}
    datasets = {
        split: DynamicPolicyDataset(
            data, _labels(tokenizer, data, cfg, device, f"{method} labels {split}"),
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
                batch, device, "patch", "dynamic", "distance", "goal_delta", "token"
            )
            sequence = batch["context_sequence"].to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            burn_in = int(batch["burn_in"][0])
            logits, state, _ = model(
                patch, goal, dynamic, distance, context_sequence=sequence, burn_in=burn_in, return_state=True
            )
            loss = F.cross_entropy(logits, target)
            # Stop head supervision: decision-frame flags over all context
            # ticks. States are detached so the stop head reads the real
            # per-tick representation without reshaping it.
            #
            # NOTE: no pos_weight rebalancing. With a pos_weight of ~6.7 the
            # optimal sigmoid under BCE sits at p* = pi*w/(pi*w+1-pi) ~= 0.50,
            # exactly on the 0.5 stop threshold: the head learned to fire a
            # stop almost every tick (online token_policy_mean_length 1.61,
            # throughput halved). Plain BCE keeps p* = pi ~= 0.13, well below
            # threshold, so stops fire only on evidence. Set stop_pos_weight
            # > 1 only if recall turns out too low (tokens never end).
            with torch.no_grad():
                _, states = model.shared_context.unroll(sequence, burn_in=burn_in, return_states=True)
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


class ContinuousEventDataset(torch.utils.data.Dataset):
    """One sample = one (episode, agent) continuous expert trajectory.

    The event segments tile the whole trajectory; per tick we carry the
    active segment's code, the action target, the termination label (1 at
    the last action of each segment, plain BCE at training), the covered
    mask and the segment-start mask. Frames are the per-tick observed
    patches/dynamics/distances, same construction as
    ``RecurrentContextDataset``. Both GRUs unroll over the full sequence
    from a zero state (they only reset at episode start), so there is no
    per-sample burn-in.
    """

    def __init__(self, segments: SegmentDataset, codes: torch.Tensor, max_ticks: int = 128):
        self.segments, self.codes = segments, codes
        self.max_ticks = int(max_ticks)
        groups: dict[tuple[str, int], list[int]] = {}
        for index in range(len(segments)):
            groups.setdefault((str(segments.episode_ids[index]), int(segments.agent_ids[index])), []).append(index)
        self.groups = [
            (episode, agent, sorted(indices, key=lambda i: int(segments.t_starts[i])))
            for (episode, agent), indices in groups.items()
        ]
        self._fields: dict = {}

    def __len__(self) -> int:
        return len(self.groups)

    def _fields_for(self, episode: str, target: tuple[int, int]):
        key = (episode, target)
        if key not in self._fields:
            self._fields[key] = distance_field(self.segments._global_maps()[episode], target)
        return self._fields[key]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        import numpy as np
        segments = self.segments
        episode, focal, indices = self.groups[index]
        first = segments[indices[0]]
        tick_end = min(
            int(segments.t_starts[indices[-1]]) + int(segments.lengths[indices[-1]]), self.max_ticks
        )
        rows, cols = first["patch"].shape[-2:]
        radius = rows // 2
        trajectories = segments._position_trajectories()[episode]
        grid = segments._global_maps()[episode]
        target = tuple(int(v) for v in segments.target[indices[0]])
        field = self._fields_for(episode, target)

        def build_frame(tick: int) -> torch.Tensor:
            position = tuple(int(v) for v in trajectories[focal][min(tick, len(trajectories[focal]) - 1)])
            patch = mark_target_patch(extract_patch(grid, position, radius), position, target, radius)
            dynamic = np.zeros((rows, cols), dtype=np.float32)
            for agent, trajectory in enumerate(trajectories):
                if agent == focal:
                    continue
                other = tuple(int(v) for v in trajectory[min(tick, len(trajectory) - 1)])
                x, y = other[0] - position[0] + radius, other[1] - position[1] + radius
                if 0 <= x < rows and 0 <= y < cols:
                    dynamic[x, y] = 1.0
            guidance = distance_patch_from_field(field, position, radius)
            return torch.from_numpy(np.stack((patch, dynamic, guidance)).astype(np.float32))

        codes = torch.zeros(tick_end, dtype=torch.long)
        actions = torch.zeros(tick_end, dtype=torch.long)
        termination = torch.zeros(tick_end)
        covered = torch.zeros(tick_end, dtype=torch.bool)
        starts = torch.zeros(tick_end, dtype=torch.bool)
        for i in indices:
            start = int(segments.t_starts[i])
            length = int(segments.lengths[i])
            end = min(start + length, tick_end)
            if start >= end:
                continue
            codes[start:end] = int(self.codes[i])
            actions[start:end] = torch.tensor(segments.actions[i][: end - start], dtype=torch.long)
            termination[end - 1] = 1.0
            covered[start:end] = True
            starts[start] = True
        return {
            "frames": torch.stack([build_frame(tick) for tick in range(tick_end)]),
            "codes": codes, "actions": actions, "termination": termination,
            "covered": covered, "segment_starts": starts,
        }


def _pad_collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Pad continuous samples to the batch's longest trajectory."""
    ticks = [item["frames"].shape[0] for item in batch]
    max_ticks = max(ticks)
    frames = torch.zeros(len(batch), max_ticks, *batch[0]["frames"].shape[1:])
    codes = torch.zeros(len(batch), max_ticks, dtype=torch.long)
    actions = torch.zeros(len(batch), max_ticks, dtype=torch.long)
    termination = torch.zeros(len(batch), max_ticks)
    covered = torch.zeros(len(batch), max_ticks, dtype=torch.bool)
    starts = torch.zeros(len(batch), max_ticks, dtype=torch.bool)
    for b, item in enumerate(batch):
        t = item["frames"].shape[0]
        frames[b, :t] = item["frames"]
        codes[b, :t] = item["codes"]
        actions[b, :t] = item["actions"]
        termination[b, :t] = item["termination"]
        covered[b, :t] = item["covered"]
        starts[b, :t] = item["segment_starts"]
    return {
        "frames": frames, "codes": codes, "actions": actions,
        "termination": termination, "covered": covered, "segment_starts": starts,
    }


def _online_dual_metrics(system, loader: DataLoader, device: torch.device) -> dict[str, float]:
    system.eval()
    sums = {
        "high_loss": 0.0, "action_loss": 0.0, "termination_loss": 0.0,
        "high_accuracy": 0.0, "action_accuracy": 0.0, "termination_accuracy": 0.0,
        "policy_termination_positive_rate": 0.0,
    }
    counts = {"high": 0, "action": 0, "term": 0}
    for batch in loader:
        out = system.unroll(
            batch["frames"].to(device),
            batch["codes"].to(device), batch["actions"].to(device),
            batch["termination"].to(device), batch["covered"].to(device),
            batch["segment_starts"].to(device),
        )
        high_count = int(out["start_count"])
        action_count = int(out["covered_count"])
        term_count = int(out["termination_total"])
        if high_count:
            sums["high_loss"] += float(out["high_loss"]) * high_count
            sums["high_accuracy"] += float(out["high_accuracy"]) * high_count
            counts["high"] += high_count
        if action_count:
            sums["action_loss"] += float(out["action_loss"]) * action_count
            sums["action_accuracy"] += float(out["action_accuracy"]) * action_count
            counts["action"] += action_count
        if term_count:
            sums["termination_loss"] += float(out["termination_loss"]) * term_count
            sums["termination_accuracy"] += float(out["termination_accuracy"]) * term_count
            sums["policy_termination_positive_rate"] += float(out.get("policy_termination_positive_rate", 0.0)) * term_count
            counts["term"] += term_count
    return {
        "high_loss": sums["high_loss"] / max(counts["high"], 1),
        "action_loss": sums["action_loss"] / max(counts["action"], 1),
        "termination_loss": sums["termination_loss"] / max(counts["term"], 1),
        "policy_termination_loss": sums["termination_loss"] / max(counts["term"], 1),
        "high_accuracy": sums["high_accuracy"] / max(counts["high"], 1),
        "action_accuracy": sums["action_accuracy"] / max(counts["action"], 1),
        "termination_accuracy": sums["termination_accuracy"] / max(counts["term"], 1),
        "policy_termination_accuracy": sums["termination_accuracy"] / max(counts["term"], 1),
        "policy_termination_positive_rate": sums["policy_termination_positive_rate"] / max(counts["term"], 1),
    }


def train_online_dual_sft(
    tokenizer_path: Path, policy_path: Path, data_dir: Path, run_dir: Path, method: str,
    data_cfg: dict, cfg: dict, device: torch.device, seed: int,
):
    """Offline SFT of the online-dual system on continuous expert trajectories.

    Both GRUs initialize from the shared GRU weights (via the tokenizer and
    SFT-policy checkpoints); the shared CNN and both codebooks stay frozen
    (docs/onlineML.md §2.2). Low-level loss = action CE + lambda_T * plain
    termination BCE (no pos_weight); high-level loss = code CE at segment
    starts.
    """
    from .dynamic_models import OnlineDualToken, load_dynamic_policy, load_dynamic_tokenizer

    seed_everything(seed + 2)
    cfg = {"batch_size": 16, "num_workers": 0, **cfg}
    tokenizer = load_dynamic_tokenizer(str(tokenizer_path), device)
    policy = load_dynamic_policy(str(policy_path), device)
    system = OnlineDualToken(tokenizer, policy).to(device)
    for name, param in system.named_parameters():
        if name.startswith("backbone") or "codebook" in name:
            param.requires_grad_(False)
    segments = {
        split: SegmentDataset(data_dir / f"segments_event_{split}.jsonl", int(data_cfg["max_segment_len"]))
        for split in ("train", "val", "test")
    }
    codes = {
        split: _labels(tokenizer, data, cfg, device, f"online dual SFT labels {split}")
        for split, data in segments.items()
    }
    datasets = {
        split: ContinuousEventDataset(data, codes[split], int(cfg.get("max_ticks", 128)))
        for split, data in segments.items()
    }
    loaders = {
        split: DataLoader(
            data, batch_size=int(cfg.get("batch_size", 16)), shuffle=split == "train",
            num_workers=int(cfg.get("num_workers", 0)), pin_memory=device.type == "cuda",
            collate_fn=_pad_collate,
        )
        for split, data in datasets.items()
    }
    optimizer = torch.optim.AdamW(
        [p for p in system.parameters() if p.requires_grad], lr=float(cfg.get("learning_rate", 3e-4))
    )
    action_loss_weight = float(cfg.get("action_loss_weight", 1.0))
    termination_weight = float(cfg.get("termination_weight", 1.0))
    checkpoint = run_dir / "models" / f"online_dual_{method}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metrics = run_dir / "metrics" / f"online_dual_{method}.json"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    best, best_state, history, stale = math.inf, None, [], 0
    patience = int(cfg.get("early_stopping_patience", 6))
    for epoch in range(1, int(cfg.get("epochs", 12)) + 1):
        system.train()
        total = seen = 0
        for batch in tqdm(loaders["train"], desc=f"online dual SFT {epoch}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            out = system.unroll(
                batch["frames"].to(device, non_blocking=device.type == "cuda"),
                batch["codes"].to(device, non_blocking=device.type == "cuda"),
                batch["actions"].to(device, non_blocking=device.type == "cuda"),
                batch["termination"].to(device, non_blocking=device.type == "cuda"),
                batch["covered"].to(device, non_blocking=device.type == "cuda"),
                batch["segment_starts"].to(device, non_blocking=device.type == "cuda"),
                action_loss_weight=action_loss_weight,
                termination_weight=termination_weight,
            )
            out["loss"].backward()
            nn.utils.clip_grad_norm_([p for p in system.parameters() if p.requires_grad], 5.0)
            optimizer.step()
            total += float(out["loss"].detach()) * len(batch["frames"])
            seen += len(batch["frames"])
        validation = _online_dual_metrics(system, loaders["val"], device)
        composite = validation["high_loss"] + validation["action_loss"] + validation["termination_loss"]
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **{f"val_{k}": v for k, v in validation.items()}}
        history.append(row)
        print(json.dumps(row))
        if composite < best - 0.001:
            best, stale = composite, 0
            best_state = {k: v.detach().cpu().clone() for k, v in system.state_dict().items()}
        else:
            stale += 1
        if patience > 0 and stale >= patience:
            print(json.dumps({"early_stop": True, "epoch": epoch, "best_val_composite": best}))
            break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in system.state_dict().items()}
    system.load_state_dict(best_state)
    system.to(device).eval()
    ckpt = system.checkpoint()
    # The frozen twin's weights travel with the checkpoint: load_online_dual
    # rebuilds the twin from the config alone, which would be random (garbage
    # branch codes) without an explicit restore.
    ckpt["twin_state_dict"] = tokenizer.state_dict()
    torch.save(ckpt, checkpoint)
    result = {
        "method": method, "architecture": "online_dual", "best_val_composite": best,
        "test": _online_dual_metrics(system, loaders["test"], device), "history": history,
        "frozen": "backbone,geometry_codebook,coordination_codebook",
    }
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
