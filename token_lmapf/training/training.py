from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from ..data.datasets import SegmentDataset, TokenPolicyDataset
from ..models.models import ConditionalVQVAE, PolicyConfig, TokenPolicy, TokenizerConfig, initialize_motion_policy, load_tokenizer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _loader(
    dataset,
    batch_size: int,
    device: torch.device,
    seed: int,
    *,
    shuffle: bool = False,
    sampler=None,
    num_workers: int = 0,
    persistent: bool = False,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        generator=generator,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=persistent and num_workers > 0,
    )


def _segment_training_loader(
    dataset: SegmentDataset,
    batch_size: int,
    device: torch.device,
    seed: int,
    uniform_length_mix: float | None = None,
    num_workers: int = 0,
) -> DataLoader:
    if uniform_length_mix is None:
        counts = Counter(dataset.action_key(index) for index in range(len(dataset)))
        length_counts = Counter(int(length) for length in dataset.lengths)
        weights = torch.tensor(
            [
                1.0 / math.sqrt(counts[dataset.action_key(index)] * length_counts[int(length)])
                for index, length in enumerate(dataset.lengths)
            ],
            dtype=torch.double,
        )
    else:
        weights = _prefix_sampling_weights(dataset.iter_sampling_records(), uniform_length_mix)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True, generator=generator)
    return _loader(
        dataset,
        batch_size,
        device,
        seed,
        sampler=sampler,
        num_workers=num_workers,
        persistent=True,
    )


def _prefix_sampling_weights(records: list[dict], uniform_length_mix: float) -> torch.Tensor:
    """Balance action modes within a length bucket without distorting token lengths.

    The target length distribution is a convex blend of the raw prefix data and
    a uniform distribution over valid lengths.  This keeps natural short
    prefixes common while giving longer prefixes extra training exposure.
    """
    if not 0.0 <= uniform_length_mix <= 1.0:
        raise ValueError("prefix_uniform_length_mix must be in [0, 1]")
    if not records:
        return torch.empty(0, dtype=torch.double)
    length_counts = Counter(int(record["length"]) for record in records)
    action_counts = Counter((int(record["length"]), tuple(record["actions"])) for record in records)
    supported_lengths = sorted(length_counts)
    raw_total = len(records)
    uniform_probability = 1.0 / len(supported_lengths)
    target_probability = {
        length: (1.0 - uniform_length_mix) * length_counts[length] / raw_total + uniform_length_mix * uniform_probability
        for length in supported_lengths
    }
    base_weights = [1.0 / math.sqrt(action_counts[(int(record["length"]), tuple(record["actions"]))]) for record in records]
    bucket_sums = Counter()
    for record, weight in zip(records, base_weights):
        bucket_sums[int(record["length"])] += weight
    return torch.tensor(
        [target_probability[int(record["length"])] * weight / bucket_sums[int(record["length"])] for record, weight in zip(records, base_weights)],
        dtype=torch.double,
    )


def _early_stopping_settings(train_cfg: dict) -> tuple[float | None, int, float]:
    """Read validation-loss stopping settings shared by tokenizer and policy."""
    target_raw = train_cfg.get("target_val_loss")
    target = None if target_raw is None else float(target_raw)
    patience = int(train_cfg.get("early_stopping_patience", 0))
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    if target is not None and target < 0:
        raise ValueError("target_val_loss must be non-negative or null")
    if patience < 0:
        raise ValueError("early_stopping_patience must be non-negative")
    if min_delta < 0:
        raise ValueError("early_stopping_min_delta must be non-negative")
    return target, patience, min_delta


def _update_early_stopping(
    value: float,
    best_value: float,
    stale_epochs: int,
    min_delta: float,
) -> tuple[float, int]:
    """Reset the patience counter only for a meaningful validation improvement."""
    if value < best_value - min_delta:
        return value, 0
    return best_value, stale_epochs + 1


@torch.no_grad()
def initialize_codebook_kmeans(
    model: ConditionalVQVAE,
    dataset: SegmentDataset,
    batch_size: int,
    device: torch.device,
    seed: int,
    num_workers: int = 0,
) -> None:
    model.eval()
    latents = []
    for batch in _loader(dataset, batch_size, device, seed, num_workers=num_workers):
        patch, distance, actions, lengths = _move(batch, device, ("patch", "distance", "actions", "length"))
        latents.append(model.encode(patch, distance, actions, lengths)[0])
    points = torch.cat(latents)
    if len(points) > 20_000:
        points = points[torch.randperm(len(points), device=device)[:20_000]]
    generator = torch.Generator(device=device).manual_seed(seed)
    first = int(torch.randint(len(points), (1,), generator=generator, device=device))
    centers = [points[first]]
    for _ in range(1, model.config.codebook_size):
        distance = torch.cdist(points, torch.stack(centers)).square().min(dim=1).values
        if float(distance.sum()) <= 1e-12:
            index = int(torch.randint(len(points), (1,), generator=generator, device=device))
        else:
            index = int(torch.multinomial(distance, 1, generator=generator))
        centers.append(points[index])
    centers_tensor = torch.stack(centers)
    for _ in range(20):
        assignments = torch.cdist(points, centers_tensor).argmin(dim=1)
        updated = []
        for code in range(model.config.codebook_size):
            members = points[assignments == code]
            updated.append(members.mean(dim=0) if len(members) else centers_tensor[code])
        new_centers = torch.stack(updated)
        if torch.allclose(new_centers, centers_tensor, atol=1e-5):
            break
        centers_tensor = new_centers
    model.codebook.weight.copy_(centers_tensor)


def _move(batch: dict[str, Any], device: torch.device, names: tuple[str, ...]) -> list[torch.Tensor]:
    non_blocking = device.type == "cuda"
    return [batch[name].to(device, non_blocking=non_blocking) for name in names]


def _endpoint(actions: list[int]) -> tuple[int, int]:
    """Endpoint relative to a segment start, used for decoder diagnostics."""
    from ..core.constants import ACTION_TO_DELTA
    x = y = 0
    for action in actions:
        dx, dy = ACTION_TO_DELTA[int(action)]
        x += dx
        y += dy
    return x, y

@torch.no_grad()
def _safety_weights(train_cfg: dict) -> tuple[float, float, float]:
    weights = (
        float(train_cfg.get("static_safety_weight", 0.5)),
        float(train_cfg.get("rollout_static_safety_weight", 0.15)),
        float(train_cfg.get("unsafe_action_margin_weight", 0.10)),
    )
    if any(weight < 0 for weight in weights):
        raise ValueError("tokenizer safety weights must be non-negative")
    return weights


def _tokenizer_objective(
    output: dict[str, torch.Tensor],
    safety: bool,
    safety_weights: tuple[float, float, float],
) -> torch.Tensor:
    loss = output["loss"]
    if safety:
        static, rollout, margin = safety_weights
        loss = (
            loss
            + static * output["static_safety_loss"]
            + rollout * output["rollout_static_safety_loss"]
            + margin * output["unsafe_action_margin_loss"]
        )
    return loss


@torch.no_grad()
def tokenizer_metrics(
    model: ConditionalVQVAE,
    loader: DataLoader,
    device: torch.device,
    desc: str | None = None,
    *,
    safety: bool = False,
    safety_weights: tuple[float, float, float] = (0.5, 0.15, 0.10),
) -> dict[str, float]:
    model.eval()
    total_loss = total_length_loss = total_tokens = correct_tokens = exact = samples = 0
    length_correct = raw_endpoint_correct = projected_endpoint_correct = projected_static_valid = 0
    code_counts = torch.zeros(model.config.codebook_size, dtype=torch.long)
    code_geometry: dict[int, dict[str, int]] = {}
    code_semantic: dict[int, dict[str, int]] = {}
    semantic_correct = 0
    decoded_valid = 0
    static_valid = 0
    static_known_safe = 0
    segment_data = loader.dataset
    batches = tqdm(loader, desc=desc, unit="batch", leave=False) if desc else loader
    for batch in batches:
        patch, distance, actions, lengths = _move(batch, device, ("patch", "distance", "actions", "length"))
        semantics = batch["semantic_id"].to(device)
        output = model(patch, distance, actions, lengths, semantics, compute_safety=safety)
        batch_size = patch.shape[0]
        total_loss += float(_tokenizer_objective(output, safety, safety_weights)) * batch_size
        total_length_loss += float(output["length_loss"]) * batch_size
        codes = output["codes"].cpu()
        code_counts += torch.bincount(codes, minlength=model.config.codebook_size)
        predicted = output["logits"].argmax(dim=-1)
        targets = output["targets"]
        mask = targets != -100
        correct_tokens += int(((predicted == targets) & mask).sum())
        total_tokens += int(mask.sum())
        raw_decoded = model.decode_codes(patch, distance, output["codes"])
        projected_decoded = model.decode_codes(patch, distance, output["codes"], static_safe=True)
        length_correct += int((output["length_logits"].argmax(dim=-1) == output["length_targets"]).sum())
        for i, sequence in enumerate(raw_decoded):
            truth = actions[i, : int(lengths[i])].tolist()
            raw_sequence = raw_decoded[i]
            projected_sequence = projected_decoded[i]
            exact += int(sequence == truth)
            decoded_valid += int(0 < len(sequence) <= model.config.max_len and all(0 <= a < 5 for a in sequence))
            sample_index = int(batch["index"][i])
            valid_path, known_safe = segment_data.static_path_status(sample_index, sequence)
            static_valid += int(valid_path)
            static_known_safe += int(known_safe)
            raw_endpoint_correct += int(_endpoint(sequence) == _endpoint(truth))
            projected_endpoint_correct += int(_endpoint(projected_sequence) == _endpoint(truth))
            projected_static_valid += int(segment_data.static_path_valid(sample_index, projected_sequence))
            code = int(codes[i])
            geometry = str(batch["geometry"][i])
            code_geometry.setdefault(code, {})[geometry] = code_geometry.setdefault(code, {}).get(geometry, 0) + 1
            semantic = str(batch["semantic"][i])
            code_semantic.setdefault(code, {})[semantic] = code_semantic.setdefault(code, {}).get(semantic, 0) + 1
        semantic_correct += int((output["semantic_logits"].argmax(dim=-1) == semantics).sum())
        samples += batch_size
    used = code_counts[code_counts > 0].float()
    probabilities = used / used.sum().clamp_min(1)
    perplexity = float(torch.exp(-(probabilities * probabilities.log()).sum())) if len(used) else 0.0
    purity_numerator = sum(max(labels.values()) for labels in code_geometry.values())
    semantic_purity_numerator = sum(max(labels.values()) for labels in code_semantic.values())
    return {
        "loss": total_loss / max(samples, 1),
        "length_loss": total_length_loss / max(samples, 1),
        "length_accuracy": length_correct / max(samples, 1),
        "token_accuracy": correct_tokens / max(total_tokens, 1),
        "exact_reconstruction": exact / max(samples, 1),
        "decoded_valid_rate": decoded_valid / max(samples, 1),
        "static_path_valid_rate": static_valid / max(samples, 1),
        "static_obstacle_avoidance_rate": static_known_safe / max(samples, 1),
        "raw_endpoint_accuracy": raw_endpoint_correct / max(samples, 1),
        "projected_endpoint_accuracy": projected_endpoint_correct / max(samples, 1),
        "projected_static_path_valid_rate": projected_static_valid / max(samples, 1),
        "codebook_usage": len(used) / model.config.codebook_size,
        "perplexity": perplexity,
        "geometry_purity": purity_numerator / max(samples, 1),
        "semantic_purity": semantic_purity_numerator / max(samples, 1),
        "semantic_accuracy": semantic_correct / max(samples, 1),
        "samples": float(samples),
    }


def evaluate_tokenizer_checkpoint(
    checkpoint_path: Path,
    data_dir: Path,
    run_dir: Path,
    method: str,
    max_len: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    num_workers: int = 0,
) -> dict[str, float]:
    """Re-evaluate a frozen tokenizer without changing its checkpoint or policy labels."""
    model = load_tokenizer(str(checkpoint_path), device)
    dataset = SegmentDataset(data_dir / f"segments_{method}_test.jsonl", max_len)
    metrics = tokenizer_metrics(
        model,
        _loader(dataset, batch_size, device, seed, num_workers=num_workers),
        device,
        desc=f"Recheck tokenizer [{method}]",
    )
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"tokenizer_{method}_recheck.json").write_text(
        json.dumps({"method": method, "checkpoint": str(checkpoint_path), "test": metrics}, indent=2),
        encoding="utf-8",
    )
    return metrics


@torch.no_grad()
def codebook_profiles(
    model: ConditionalVQVAE,
    dataset: SegmentDataset,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
) -> list[dict]:
    profiles = {
        code: {"count": 0, "semantics": Counter(), "geometries": Counter(), "actions": Counter(), "episodes": set()}
        for code in range(model.config.codebook_size)
    }
    for batch in _loader(dataset, batch_size, device, 0, num_workers=num_workers):
        patch, distance, actions, lengths = _move(batch, device, ("patch", "distance", "actions", "length"))
        codes = model.encode_codes(patch, distance, actions, lengths).cpu().tolist()
        for code, index in zip(codes, batch["index"].tolist()):
            record = dataset.record(int(index))
            profile = profiles[int(code)]
            profile["count"] += 1
            profile["semantics"][record.get("semantic", "unknown")] += 1
            profile["geometries"][record.get("geometry", "unknown")] += 1
            profile["actions"]["-".join(map(str, record["actions"]))] += 1
            profile["episodes"].add(record["episode_id"])
    output = []
    for code, profile in profiles.items():
        count = int(profile["count"])
        output.append({
            "code": code,
            "count": count,
            "dominant_semantic": profile["semantics"].most_common(1)[0][0] if count else None,
            "semantic_purity": profile["semantics"].most_common(1)[0][1] / count if count else 0.0,
            "dominant_geometry": profile["geometries"].most_common(1)[0][0] if count else None,
            "representative_actions": profile["actions"].most_common(3),
            "map_count": len(profile["episodes"]),
            "semantic_counts": dict(profile["semantics"]),
        })
    return output


def train_tokenizer(
    data_dir: Path,
    run_dir: Path,
    method: str,
    data_cfg: dict,
    train_cfg: dict,
    device: torch.device,
    seed: int,
) -> tuple[Path, dict]:
    seed_everything(seed)
    max_len = int(data_cfg["max_segment_len"])
    train_data = SegmentDataset(data_dir / f"segments_{method}_train.jsonl", max_len)
    val_data = SegmentDataset(data_dir / f"segments_{method}_val.jsonl", max_len)
    test_data = SegmentDataset(data_dir / f"segments_{method}_test.jsonl", max_len)
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    train_loader = _segment_training_loader(
        train_data,
        batch_size,
        device,
        seed,
        float(train_cfg.get("prefix_uniform_length_mix", 0.35)) if method == "event_prefix" else None,
        num_workers=num_workers,
    )
    val_loader = _loader(
        val_data,
        batch_size,
        device,
        seed,
        num_workers=num_workers,
        persistent=True,
    )
    config = TokenizerConfig(
        codebook_size=int(train_cfg["codebook_size"]),
        embedding_dim=int(train_cfg["embedding_dim"]),
        hidden_dim=int(train_cfg["hidden_dim"]),
        max_len=max_len,
        commitment_beta=float(train_cfg.get("commitment_beta", 0.25)),
        reconstruction_weight=float(train_cfg.get("reconstruction_weight", 1.0)),
        diversity_weight=float(train_cfg.get("diversity_weight", 0.1)),
        semantic_weight=float(train_cfg.get("semantic_weight", 0.2)),
        decoder_type=str(train_cfg.get("decoder_type", "parallel_transformer_length")),
        length_weight=float(train_cfg.get("length_weight", 0.5)),
        decoder_heads=int(train_cfg.get("decoder_heads", 4)),
        decoder_layers=int(train_cfg.get("decoder_layers", 2)),
        decoder_feedforward_dim=int(train_cfg.get("decoder_feedforward_dim", int(train_cfg["hidden_dim"]) * 4)),
        decoder_dropout=float(train_cfg.get("decoder_dropout", 0.1)),
        code_semantic_weight=float(train_cfg.get("code_semantic_weight", 0.0)),
        code_semantic_temperature=float(train_cfg.get("code_semantic_temperature", 0.25)),
        code_length_weight=float(train_cfg.get("code_length_weight", 0.0)),
    )
    model = ConditionalVQVAE(config).to(device)
    semantic_counts = Counter(train_data.semantic_name(index) for index in range(len(train_data)))
    from .data import SEMANTIC_NAMES
    semantic_weights = torch.tensor(
        [1.0 / math.sqrt(max(semantic_counts.get(name, 0), 1)) for name in SEMANTIC_NAMES],
        dtype=torch.float32,
        device=device,
    )
    model.semantic_class_weights.copy_(semantic_weights / semantic_weights.mean())
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    history = []
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / f"tokenizer_{method}.pt"
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    representation_epochs = int(train_cfg["epochs"])
    safety_weights = _safety_weights(train_cfg)
    if warmup_epochs >= representation_epochs:
        raise ValueError(
            f"tokenizer warmup_epochs ({warmup_epochs}) must be smaller than representation epochs ({representation_epochs}); "
            "otherwise VQ training and checkpointing never begin"
        )
    target_val_loss, early_stopping_patience, early_stopping_min_delta = _early_stopping_settings(train_cfg)
    early_stop_best = math.inf
    stale_epochs = 0
    stop_reason = None
    representation_best_loss = math.inf
    representation_best_state = None
    safety_best_loss = math.inf
    safety_epoch = representation_epochs + 1
    epoch_bar = tqdm(
        range(1, representation_epochs + 2),
        desc=f"Train tokenizer [{method}]",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in epoch_bar:
        safety_stage = epoch == safety_epoch
        if safety_stage:
            assert representation_best_state is not None
            model.load_state_dict(representation_best_state)
            for name in (
                "map_encoder", "action_embedding", "action_encoder", "to_latent", "codebook", "semantic_head",
            ):
                for parameter in getattr(model, name).parameters():
                    parameter.requires_grad_(False)
            model.code_semantic_logits.requires_grad_(False)
            model.code_length_logits.requires_grad_(False)
            optimizer = torch.optim.Adam(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                lr=float(train_cfg["learning_rate"]),
            )
        if epoch == warmup_epochs + 1 and warmup_epochs > 0:
            initialize_codebook_kmeans(model, train_data, batch_size, device, seed, num_workers=num_workers)
            # The warm-up optimizer moments describe a continuous latent model.
            # After k-means introduces the discrete codebook, retaining those
            # moments creates a sharp, avoidable loss spike in the decoder and
            # especially in the independent length head. Reset only Adam's
            # state; MapEncoder and all learned weights remain unchanged.
            if bool(train_cfg.get("reset_optimizer_after_codebook_init", True)):
                optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
        model.train()
        train_loss = train_length_loss = torch.zeros((), device=device)
        seen = 0
        for batch in tqdm(train_loader, desc=f"  epoch {epoch} train", unit="batch", leave=False):
            patch, distance, actions, lengths, semantics = _move(
                batch, device, ("patch", "distance", "actions", "length", "semantic_id")
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(
                patch,
                distance,
                actions,
                lengths,
                semantics,
                quantize=epoch > warmup_epochs,
                compute_safety=safety_stage,
            )
            loss = _tokenizer_objective(output, safety_stage, safety_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            # Accumulate on-device tensors; a single .item() at epoch end
            # avoids one CUDA sync per batch (small-model bottleneck).
            train_loss = train_loss + loss.detach() * patch.shape[0]
            train_length_loss = train_length_loss + output["length_loss"].detach() * patch.shape[0]
            seen += patch.shape[0]
        train_loss_value = float(train_loss) / max(seen, 1)
        train_length_value = float(train_length_loss) / max(seen, 1)
        validation = tokenizer_metrics(
            model,
            val_loader,
            device,
            desc=f"  epoch {epoch} val",
            safety=safety_stage,
            safety_weights=safety_weights,
        )
        row = {
            "epoch": epoch,
            "stage": "safety" if safety_stage else "representation",
            "train_loss": train_loss_value,
            "train_length_loss": train_length_value,
            **{f"val_{k}": v for k, v in validation.items()},
        }
        history.append(row)
        epoch_bar.set_postfix(train_loss=f"{row['train_loss']:.4f}", val_loss=f"{validation['loss']:.4f}")
        if not safety_stage and epoch > warmup_epochs and validation["loss"] < representation_best_loss:
            representation_best_loss = validation["loss"]
            representation_best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if safety_stage and validation["loss"] < safety_best_loss:
            safety_best_loss = validation["loss"]
            torch.save(model.checkpoint(), checkpoint_path)
        if safety_stage:
            break
        if not safety_stage and epoch > warmup_epochs:
            early_stop_best, stale_epochs = _update_early_stopping(
                validation["loss"], early_stop_best, stale_epochs, early_stopping_min_delta
            )
            if target_val_loss is not None and validation["loss"] <= target_val_loss:
                stop_reason = f"val_loss ({validation['loss']:.6f}) reached target_val_loss ({target_val_loss:.6f})"
            elif early_stopping_patience and stale_epochs >= early_stopping_patience:
                stop_reason = (
                    f"val_loss did not improve by at least {early_stopping_min_delta:.6f} "
                    f"for {stale_epochs} epoch(s)"
                )
            if stop_reason is not None:
                # Do not terminate the end-to-end run: the next epoch is the
                # mandatory decoder-only safety refinement.
                safety_epoch = epoch + 1
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = tokenizer_metrics(
        model,
        _loader(test_data, batch_size, device, seed, num_workers=num_workers),
        device,
        desc=f"Test tokenizer [{method}]",
    )
    full_event_test = None
    if method == "event_prefix":
        full_event_data = SegmentDataset(data_dir / "segments_event_test.jsonl", max_len)
        full_event_test = tokenizer_metrics(
            model,
            _loader(full_event_data, batch_size, device, seed, num_workers=num_workers),
            device,
            desc="Test full event",
        )
    result = {
        "method": method,
        "best_val_loss": safety_best_loss,
        "test": test_metrics,
        "full_event_test": full_event_test,
        "history": history,
        "training": {
            "representation_epochs_completed": sum(row["stage"] == "representation" for row in history),
            "safety_epochs_completed": sum(row["stage"] == "safety" for row in history),
            "safety_weights": dict(zip(("static", "rollout", "unsafe_margin"), safety_weights)),
            "representation_stopped_early": stop_reason is not None,
            "representation_stop_reason": stop_reason,
            "target_val_loss": target_val_loss,
            "early_stopping_patience": early_stopping_patience,
            "early_stopping_min_delta": early_stopping_min_delta,
        },
    }
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"tokenizer_{method}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (metrics_dir / f"codebook_{method}.json").write_text(
        json.dumps(codebook_profiles(model, test_data, batch_size, device, num_workers=num_workers), indent=2),
        encoding="utf-8",
    )
    return checkpoint_path, result


@torch.no_grad()
def encode_labels(
    model: ConditionalVQVAE,
    dataset: SegmentDataset,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
) -> torch.Tensor:
    labels = []
    for batch in _loader(dataset, batch_size, device, 0, num_workers=num_workers):
        patch, distance, actions, lengths = _move(batch, device, ("patch", "distance", "actions", "length"))
        labels.append(model.encode_codes(patch, distance, actions, lengths).cpu())
    return torch.cat(labels) if labels else torch.empty(0, dtype=torch.long)


@torch.no_grad()
def policy_metrics(model: TokenPolicy, loader: DataLoader, device: torch.device, desc: str | None = None) -> dict[str, float]:
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct1 = torch.zeros((), device=device, dtype=torch.long)
    correct5 = torch.zeros((), device=device, dtype=torch.long)
    total = 0
    batches = tqdm(loader, desc=desc, unit="batch", leave=False) if desc else loader
    for batch in batches:
        patch, goal, dynamic, motion, distance, history_patches, history_codes, history_metadata, history_mask, labels = _move(
            batch,
            device,
            ("patch", "goal_delta", "dynamic", "motion", "distance", "history_patches", "history_codes", "history_metadata", "history_mask", "token"),
        )
        logits = model(
            patch, goal, dynamic, distance,
            history_patches=history_patches,
            history_codes=history_codes,
            history_metadata=history_metadata,
            history_mask=history_mask,
            motion=motion,
        )
        loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum")
        correct1 += (logits.argmax(-1) == labels).sum()
        k = min(5, logits.shape[-1])
        correct5 += (logits.topk(k, dim=-1).indices == labels[:, None]).any(dim=-1).sum()
        total += len(labels)
    loss_value, correct1_value, correct5_value = torch.stack(
        (loss_sum, correct1.to(loss_sum.dtype), correct5.to(loss_sum.dtype))
    ).cpu().tolist()
    denominator = max(total, 1)
    return {
        "loss": loss_value / denominator,
        "top1": correct1_value / denominator,
        "top5": correct5_value / denominator,
        "samples": float(total),
    }


def policy_supervision_method(method: str) -> str:
    """Return the segment source used to supervise a policy checkpoint.

    ``event_prefix`` is tokenizer-only augmentation: every prefix shares the
    same start state, so it must not be used as PolicyNet labels. The policy
    instead learns the complete natural Event segment selected by the expert.
    """
    if method != "event_prefix":
        raise ValueError("PolicyNet is defined only for the event_prefix tokenizer")
    return "event"


def train_policy(
    tokenizer: ConditionalVQVAE,
    data_dir: Path,
    run_dir: Path,
    method: str,
    data_cfg: dict,
    train_cfg: dict,
    device: torch.device,
    seed: int,
    source_method: str | None = None,
) -> tuple[Path, dict]:
    seed_everything(seed + 1)
    max_len = int(data_cfg["max_segment_len"])
    source_method = source_method or policy_supervision_method(method)
    segments = {split: SegmentDataset(data_dir / f"segments_{source_method}_{split}.jsonl", max_len) for split in ("train", "val", "test")}
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    labels = {
        split: encode_labels(tokenizer, dataset, batch_size, device, num_workers=num_workers)
        for split, dataset in segments.items()
    }
    history_length = int(train_cfg.get("history_length", 4))
    motion_history_ticks = int(train_cfg.get("motion_history_ticks", 0))
    datasets = {
        split: TokenPolicyDataset(
            segments[split], labels[split], history_length=history_length,
            motion_history_ticks=motion_history_ticks,
        )
        for split in segments
    }
    loaders = {
        "train": _loader(
            datasets["train"], batch_size, device, seed + 1,
            shuffle=True, num_workers=num_workers, persistent=True,
        ),
        "val": _loader(
            datasets["val"], batch_size, device, seed + 1,
            num_workers=num_workers, persistent=True,
        ),
    }
    config = PolicyConfig(
        codebook_size=tokenizer.config.codebook_size,
        hidden_dim=int(train_cfg["hidden_dim"]),
        history_length=history_length,
        num_heads=int(train_cfg.get("num_heads", 4)),
        num_layers=int(train_cfg.get("num_layers", 2)),
        feedforward_dim=int(train_cfg.get("feedforward_dim", int(train_cfg["hidden_dim"]) * 4)),
        dropout=float(train_cfg.get("dropout", 0.1)),
        motion_history_ticks=motion_history_ticks,
    )
    checkpoint_path = run_dir / "models" / f"policy_{method}.pt"
    if motion_history_ticks > 0 and bool(train_cfg.get("warm_start_motion", True)) and checkpoint_path.exists():
        model = initialize_motion_policy(str(checkpoint_path), motion_history_ticks, device)
    else:
        model = TokenPolicy(config).to(device)
    label_counts = torch.bincount(labels["train"], minlength=config.codebook_size).float().to(device)
    policy_weights = label_counts.clamp_min(1).rsqrt()
    policy_weights = policy_weights / policy_weights.mean()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    # A motion warm-start initially reproduces the legacy policy exactly.
    # Preserve that migrated baseline when the short fine-tune does not beat
    # it instead of unconditionally replacing a known-good checkpoint.
    baseline_validation = policy_metrics(model, loaders["val"], device, desc="  motion warm-start val")
    best_loss = baseline_validation["loss"]
    torch.save(model.checkpoint(), checkpoint_path)
    history = []
    target_val_loss, early_stopping_patience, early_stopping_min_delta = _early_stopping_settings(train_cfg)
    early_stop_best = best_loss
    stale_epochs = 0
    stop_reason = None
    epoch_bar = tqdm(range(1, int(train_cfg["epochs"]) + 1), desc=f"Train policy [{method}]", unit="epoch", dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        loss_sum = torch.zeros((), device=device)
        total = 0
        for batch in tqdm(loaders["train"], desc=f"  epoch {epoch} train", unit="batch", leave=False):
            patch, goal, dynamic, motion, distance, history_patches, history_codes, history_metadata, history_mask, target = _move(
                batch,
                device,
                ("patch", "goal_delta", "dynamic", "motion", "distance", "history_patches", "history_codes", "history_metadata", "history_mask", "token"),
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                patch, goal, dynamic, distance,
                history_patches=history_patches,
                history_codes=history_codes,
                history_metadata=history_metadata,
                history_mask=history_mask,
                motion=motion,
            )
            loss = nn.functional.cross_entropy(logits, target, weight=policy_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            # Accumulate on-device; one .item() at epoch end avoids a CUDA
            # sync per batch (small-model bottleneck).
            loss_sum = loss_sum + loss.detach() * len(target)
            total += len(target)
        train_loss_value = float(loss_sum) / max(total, 1)
        validation = policy_metrics(model, loaders["val"], device, desc=f"  epoch {epoch} val")
        epoch_bar.set_postfix(train_loss=f"{train_loss_value:.4f}", val_loss=f"{validation['loss']:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss_value, **{f"val_{k}": v for k, v in validation.items()}})
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            torch.save(model.checkpoint(), checkpoint_path)
        early_stop_best, stale_epochs = _update_early_stopping(
            validation["loss"], early_stop_best, stale_epochs, early_stopping_min_delta
        )
        if target_val_loss is not None and validation["loss"] <= target_val_loss:
            stop_reason = f"val_loss ({validation['loss']:.6f}) reached target_val_loss ({target_val_loss:.6f})"
            print(f"Early stopping policy: {stop_reason}")
            break
        if early_stopping_patience and stale_epochs >= early_stopping_patience:
            stop_reason = (
                f"val_loss did not improve by at least {early_stopping_min_delta:.6f} "
                f"for {stale_epochs} epoch(s)"
            )
            print(f"Early stopping policy: {stop_reason}")
            break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    result = {
        "method": method,
        "architecture": "spatial_temporal_transformer",
        "history_length": history_length,
        "motion_history_ticks": motion_history_ticks,
        "supervision_method": source_method,
        "best_val_loss": best_loss,
        "test": policy_metrics(
            model,
            _loader(datasets["test"], batch_size, device, seed + 1, num_workers=num_workers),
            device,
            desc=f"Test policy [{method}]",
        ),
        "history": history,
        "warm_start_validation": baseline_validation,
        "training": {
            "epochs_completed": len(history),
            "stopped_early": stop_reason is not None,
            "stop_reason": stop_reason,
            "target_val_loss": target_val_loss,
            "early_stopping_patience": early_stopping_patience,
            "early_stopping_min_delta": early_stopping_min_delta,
        },
    }
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"policy_{method}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint_path, result
