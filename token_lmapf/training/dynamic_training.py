from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler, Subset
from tqdm.auto import tqdm

from ..data.datasets import SegmentDataset
from ..models.dynamic_models import (
    DynamicDualVQVAE,
    DynamicTokenizerConfig,
    RecurrentDualTokenPolicy,
    policy_from_tokenizer,
)
from ..core.constants import ACTION_TO_DELTA
from ..core.geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch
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
def dynamic_tokenizer_metrics(
    model: DynamicDualVQVAE, loader: DataLoader, device: torch.device,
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
        validation = dynamic_tokenizer_metrics(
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
        raise RuntimeError("dynamic tokenizer produced no checkpoint")
    model.load_state_dict(best_state); model.to(device).eval()
    checkpoint = run_dir / "models" / f"tokenizer_{method}.pt"; checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint(), checkpoint)
    result = {"method": method, "architecture": "deterministic_spatial_tokenizer", "best_val_loss": best,
              "test": dynamic_tokenizer_metrics(model, loaders["test"], device, desc="test tokenizer"), "history": history}
    metrics = run_dir / "metrics" / f"tokenizer_{method}.json"; metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result


def evaluate_dynamic_tokenizer_checkpoint(
    checkpoint_path: Path, data_dir: Path, run_dir: Path, method: str,
    data_cfg: dict, cfg: dict, device: torch.device,
):
    from ..models.dynamic_models import load_dynamic_tokenizer
    model = load_dynamic_tokenizer(str(checkpoint_path), device)
    segments = SegmentDataset(data_dir / f"segments_{method}_test.jsonl", int(data_cfg["max_segment_len"]))
    dataset = RecurrentContextDataset(
            segments, int(cfg.get("burn_in", 4)), int(cfg.get("recurrence", 8)),
        )
    metrics = dynamic_tokenizer_metrics(
        model, _loader(dataset, cfg, device, False), device,
        desc="recheck tokenizer",
    )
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


class PersistentPolicyDataset(torch.utils.data.Dataset):
    """One full expert episode sequence per agent with persistent hidden state."""

    def __init__(self, segments: SegmentDataset):
        self.segments = segments
        self.max_len = int(segments.max_len)
        self._fields: dict[tuple[str, tuple[int, int]], np.ndarray] = {}
        split = segments.path.stem.rsplit("_", 1)[-1]
        persistent_dir = segments.path.parent / f"persistent_policy_{split}"
        persistent_path = segments.path.parent / f"persistent_policy_{split}.npz"
        self._persistent_arrays: dict[str, np.ndarray] | None = None
        self._persistent_archive = None
        self._persistent_path: Path | None = None
        self._persistent_chunk_offsets: np.ndarray | None = None
        self._persistent_chunk_cache: dict[int, dict[str, np.ndarray]] = {}
        if (
            not persistent_path.exists()
            and persistent_dir.is_dir()
            and (persistent_dir / "metadata.npz").exists()
        ):
            with np.load(persistent_dir / "metadata.npz", allow_pickle=False) as cached:
                if int(cached["max_len"]) != self.max_len:
                    raise ValueError(f"persistent policy max_len mismatch: {persistent_dir}")
            self._persistent_arrays = {
                name: np.load(persistent_dir / f"{name}.npy", mmap_mode="r")
                for name in (
                    "frames", "valid_ticks", "segment_actions",
                    "segment_lengths", "segment_starts",
                )
            }
            self.samples: list[dict[str, torch.Tensor]] = []
            self.expert_latents: torch.Tensor | None = None
            return
        if persistent_path.exists():
            with np.load(persistent_path, allow_pickle=False) as cached:
                if int(cached["max_len"]) != self.max_len:
                    raise ValueError(f"persistent policy max_len mismatch: {persistent_path}")
                if "chunk_count" in cached:
                    # Keep the archive closed until a consumer actually asks for a
                    # sample. On Windows DataLoader workers are spawned, so an open
                    # NpzFile cannot safely be inherited by the workers.
                    self._persistent_path = persistent_path
                    self._persistent_chunk_offsets = np.asarray(cached["chunk_offsets"], dtype=np.int64)
                    self.samples = []
                    self.expert_latents: torch.Tensor | None = None
                    return
                frames = cached["frames"]
                valid_ticks = cached["valid_ticks"]
                actions = cached["segment_actions"]
                lengths = cached["segment_lengths"]
                starts = cached["segment_starts"]
            self.samples = [
                {
                    "frames": torch.from_numpy(frames[index]),
                    "segment_actions": torch.from_numpy(actions[index].astype(np.int64)),
                    "segment_lengths": torch.from_numpy(lengths[index].astype(np.int64)),
                    "segment_starts": torch.from_numpy(starts[index]),
                    "stop_labels": torch.from_numpy(starts[index].astype(np.float32)),
                    "stop_valid": torch.from_numpy(
                        valid_ticks[index] & (np.arange(valid_ticks.shape[1]) > 0)
                    ),
                }
                for index in range(frames.shape[0])
            ]
            self.expert_latents: torch.Tensor | None = None
            return
        by_agent: dict[tuple[str, int], list[int]] = {}
        for index, (episode, agent) in enumerate(zip(segments.episode_ids, segments.agent_ids)):
            by_agent.setdefault((str(episode), int(agent)), []).append(index)
        maps = segments._global_maps()
        positions_by_episode = segments._position_trajectories()
        targets_by_episode = segments._target_trajectories()
        self.samples: list[dict[str, torch.Tensor]] = []
        for (episode, focal), indices in sorted(by_agent.items()):
            grid = maps[episode]
            trajectories = positions_by_episode[episode]
            target_trajectories = targets_by_episode[episode]
            steps = len(trajectories[focal]) - 1
            rows, cols = segments.patch[indices[0]].shape[-2:]
            radius = rows // 2
            frames = np.zeros((steps, 3, rows, cols), dtype=np.float32)
            for tick in range(steps):
                position = tuple(int(v) for v in trajectories[focal][tick])
                target = tuple(int(v) for v in target_trajectories[focal][tick])
                patch = mark_target_patch(extract_patch(grid, position, radius), position, target, radius)
                dynamic = np.zeros((rows, cols), dtype=np.float32)
                for agent, trajectory in enumerate(trajectories):
                    if agent == focal:
                        continue
                    other = tuple(int(v) for v in trajectory[tick])
                    x, y = other[0] - position[0] + radius, other[1] - position[1] + radius
                    if 0 <= x < rows and 0 <= y < cols:
                        dynamic[x, y] = 1.0
                field_key = (episode, target)
                if field_key not in self._fields:
                    self._fields[field_key] = distance_field(grid, target)
                guidance = distance_patch_from_field(self._fields[field_key], position, radius)
                frames[tick] = np.stack((patch, dynamic, guidance)).astype(np.float32)
            actions = torch.zeros(steps, self.max_len, dtype=torch.long)
            lengths = torch.zeros(steps, dtype=torch.long)
            starts = torch.zeros(steps, dtype=torch.bool)
            for index in indices:
                start = int(segments.t_starts[index])
                length = int(segments.lengths[index])
                if not 0 <= start < steps:
                    raise ValueError("segment start falls outside expert episode")
                if start + length > steps:
                    raise ValueError("segment crosses expert episode horizon")
                actions[start, :length] = torch.from_numpy(segments.actions[index, :length].astype(np.int64))
                lengths[start] = length
                starts[start] = True
            stop_labels = starts.float()
            stop_valid = torch.ones(steps, dtype=torch.bool)
            stop_valid[0] = False  # no active token exists before the first action
            self.samples.append({
                "frames": torch.from_numpy(frames),
                "segment_actions": actions,
                "segment_lengths": lengths,
                "segment_starts": starts,
                "stop_labels": stop_labels,
                "stop_valid": stop_valid,
            })
        self.expert_latents: torch.Tensor | None = None

    def raw_item(self, index: int) -> dict[str, torch.Tensor]:
        if self._persistent_path is not None:
            assert self._persistent_chunk_offsets is not None
            if self._persistent_archive is None:
                self._persistent_archive = np.load(self._persistent_path, allow_pickle=False)
            chunk = int(np.searchsorted(self._persistent_chunk_offsets, index, side="right") - 1)
            local = int(index - self._persistent_chunk_offsets[chunk])
            if chunk not in self._persistent_chunk_cache:
                self._persistent_chunk_cache[chunk] = {
                    name: self._persistent_archive[f"{name}_{chunk:04d}"]
                    for name in (
                        "frames", "valid_ticks", "segment_actions",
                        "segment_lengths", "segment_starts",
                    )
                }
                while len(self._persistent_chunk_cache) > 2:
                    self._persistent_chunk_cache.pop(next(iter(self._persistent_chunk_cache)))
            arrays = self._persistent_chunk_cache[chunk]
            valid = np.asarray(arrays["valid_ticks"][local], dtype=np.bool_)
            return {
                "frames": torch.from_numpy(np.array(arrays["frames"][local], copy=True)),
                "segment_actions": torch.from_numpy(
                    np.array(arrays["segment_actions"][local], dtype=np.int64, copy=True)
                ),
                "segment_lengths": torch.from_numpy(
                    np.array(arrays["segment_lengths"][local], dtype=np.int64, copy=True)
                ),
                "segment_starts": torch.from_numpy(
                    np.array(arrays["segment_starts"][local], dtype=np.bool_, copy=True)
                ),
                "stop_labels": torch.from_numpy(
                    np.array(arrays["segment_starts"][local], dtype=np.float32, copy=True)
                ),
                "stop_valid": torch.from_numpy(valid & (np.arange(valid.shape[0]) > 0)),
            }
        if self._persistent_arrays is None:
            return self.samples[index]
        arrays = self._persistent_arrays
        valid = np.asarray(arrays["valid_ticks"][index], dtype=np.bool_)
        return {
            "frames": torch.from_numpy(np.array(arrays["frames"][index], copy=True)),
            "segment_actions": torch.from_numpy(
                np.array(arrays["segment_actions"][index], dtype=np.int64, copy=True)
            ),
            "segment_lengths": torch.from_numpy(
                np.array(arrays["segment_lengths"][index], dtype=np.int64, copy=True)
            ),
            "segment_starts": torch.from_numpy(
                np.array(arrays["segment_starts"][index], dtype=np.bool_, copy=True)
            ),
            "stop_labels": torch.from_numpy(
                np.array(arrays["segment_starts"][index], dtype=np.float32, copy=True)
            ),
            "stop_valid": torch.from_numpy(valid & (np.arange(valid.shape[0]) > 0)),
        }

    def set_expert_latents(self, expert_latents: torch.Tensor) -> None:
        first = self.raw_item(0)
        expected = (len(self), first["frames"].shape[0])
        if expert_latents.shape[:2] != expected:
            raise ValueError("persistent policy expert latents have incompatible shape")
        self.expert_latents = expert_latents.cpu()

    def __len__(self) -> int:
        return (
            int(self._persistent_chunk_offsets[-1]) if self._persistent_path is not None else
            int(self._persistent_arrays["frames"].shape[0])
            if self._persistent_arrays is not None else len(self.samples)
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = dict(self.raw_item(index))
        # Worker copies deliberately do not receive the large latent target
        # tensor. The main process gathers it by index after prefetching.
        if self.expert_latents is not None:
            item["expert_latent"] = self.expert_latents[index]
        item["index"] = torch.tensor(index, dtype=torch.long)
        return item

    def __getstate__(self):
        """Make spawned DataLoader workers reopen their own archive lazily."""
        state = self.__dict__.copy()
        state["_persistent_archive"] = None
        state["_persistent_chunk_cache"] = {}
        state["expert_latents"] = None
        # All worker reads come from the persistent archive. Keeping the
        # original SegmentDataset would replicate its dense arrays in every
        # spawned Windows worker.
        if state.get("_persistent_path") is not None:
            state["segments"] = None
            state["_fields"] = {}
        return state

    def training_indices(self, seed: int) -> np.ndarray:
        """Shuffle chunks, then samples within each chunk, for cache locality."""
        rng = np.random.default_rng(int(seed))
        if self._persistent_chunk_offsets is None:
            return rng.permutation(len(self)).astype(np.int64, copy=False)
        chunks = np.arange(len(self._persistent_chunk_offsets) - 1)
        rng.shuffle(chunks)
        blocks = []
        for chunk in chunks:
            lo = int(self._persistent_chunk_offsets[chunk])
            hi = int(self._persistent_chunk_offsets[chunk + 1])
            block = np.arange(lo, hi, dtype=np.int64)
            rng.shuffle(block)
            blocks.append(block)
        return np.concatenate(blocks) if blocks else np.empty(0, dtype=np.int64)


class PersistentRandomSampler(Sampler[int]):
    """Epoch-seeded, chunk-local random sampler for persistent NPZ data."""

    def __init__(self, dataset: PersistentPolicyDataset, seed: int):
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        return iter(self.dataset.training_indices(self.seed + self.epoch).tolist())

    def __len__(self) -> int:
        return len(self.dataset)


def persistent_policy_collate(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """CPU worker-side stacking for full persistent policy sequences."""
    if not samples:
        raise ValueError("persistent policy collate received an empty batch")
    return {
        name: torch.stack([sample[name] for sample in samples])
        for name in samples[0]
    }


def _persistent_stop_pos_weight(dataset: PersistentPolicyDataset) -> float:
    positives = total = 0
    for index in range(len(dataset)):
        sample = dataset.raw_item(index)
        positives += int(sample["stop_labels"][sample["stop_valid"]].sum())
        total += int(sample["stop_valid"].sum())
    return float(total - positives) / max(float(positives), 1.0)


def _offline_policy_objective(
    model: RecurrentDualTokenPolicy,
    states: torch.Tensor,
    spatial: torch.Tensor,
    reference_states: torch.Tensor,
    segment_starts: torch.Tensor,
    expert_latents: torch.Tensor,
    stop_labels: torch.Tensor,
    stop_valid: torch.Tensor,
    *,
    stop_pos_weight: float,
    stop_weight: float = 0.5,
    context_anchor_weight: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Pure offline train-policy loss; intentionally has no action input."""
    start_rows = torch.nonzero(segment_starts)
    start_states = states[start_rows[:, 0], start_rows[:, 1]]
    start_spatial = spatial[start_rows[:, 0], start_rows[:, 1]]
    planned = model.planner(start_states, start_spatial)
    predicted_latents = model.latent_head(planned)
    targets = expert_latents[segment_starts]
    latent_mse = F.mse_loss(predicted_latents, targets)
    stop_logits = model.stop_head(states).squeeze(-1)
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
        latent, _ = tokenizer.encode(
            patch, distance, actions, lengths, dynamic,
            context_sequence=batch["context_sequence"].to(device), burn_in=int(batch["burn_in"][0]),
        )
        output.append(latent.cpu())
    return torch.cat(output)


@torch.no_grad()
def _persistent_expert_latents(
    tokenizer: DynamicDualVQVAE,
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
    tokenizer: DynamicDualVQVAE,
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
    tokenizer: DynamicDualVQVAE,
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
    model: RecurrentDualTokenPolicy,
    tokenizer: DynamicDualVQVAE,
    dataset: PersistentPolicyDataset,
    batch_size: int,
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
        starts = range(0, len(dataset), int(batch_size))
        if desc is not None:
            starts = tqdm(starts, total=math.ceil(len(dataset) / int(batch_size)), desc=desc, leave=False)
        for lo in starts:
            indices = range(lo, min(lo + int(batch_size), len(dataset)))
            items = [dataset.raw_item(index) for index in indices]
            frames = torch.stack([item["frames"] for item in items]).to(device)
            actions = torch.stack([item["segment_actions"] for item in items]).to(device)
            lengths = torch.stack([item["segment_lengths"] for item in items]).to(device)
            starts = torch.stack([item["segment_starts"] for item in items]).to(device)
            stop_labels = torch.stack([item["stop_labels"] for item in items]).to(device)
            stop_valid = torch.stack([item["stop_valid"] for item in items]).to(device)
            if dataset.expert_latents is None:
                raise ValueError("expert deterministic latents were not prepared")
            expert_latents = dataset.expert_latents[lo : lo + len(indices)].to(device)
            _, states = model.shared_context.unroll(frames, return_states=True)
            flat_spatial = model.shared_context.backbone(
                frames.reshape(-1, *frames.shape[2:])
            )
            spatial = flat_spatial.view(*frames.shape[:2], *flat_spatial.shape[1:])
            flat_features = model.planner(
                states.reshape(-1, states.shape[-1]),
                spatial.reshape(-1, *spatial.shape[2:]),
            )
            policy_latents = model.latent_head(flat_features).view(
                *states.shape[:2], -1,
            )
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
            stop_logits = model.stop_head(states).squeeze(-1)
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
            for batch_index in range(frames.shape[0]):
                duration = 0
                for tick in range(frames.shape[1]):
                    if tick > 0 and bool(torch.sigmoid(stop_logits[batch_index, tick]) >= float(stop_threshold)):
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
    """Train policy on full expert episodes with deployment-matched hidden state."""
    seed_everything(seed + 1)
    checkpoint = run_dir / "models" / f"policy_{method}.pt"
    training_checkpoint = run_dir / "models" / f"policy_{method}_training.pt"
    if bool(cfg.get("resume", True)) and training_checkpoint.exists():
        header = torch.load(training_checkpoint, map_location="cpu", weights_only=True)
        if header.get("training_mode") != "deterministic_spatial":
            raise ValueError(
                "existing train-policy state is stochastic or legacy; remove it and "
                "rerun train-policy from epoch 1"
            )
    elif bool(cfg.get("resume", True)) and checkpoint.exists():
        header = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if header.get("architecture") != "deterministic_spatial_policy":
            raise ValueError(
                "existing policy checkpoint is stochastic or legacy; remove it and rerun train-policy"
            )
    segments = {
        split: SegmentDataset(
            data_dir / f"segments_{source_method}_{split}.jsonl",
            int(data_cfg["max_segment_len"]),
        )
        for split in ("train", "val", "test")
    }
    datasets = {split: PersistentPolicyDataset(data) for split, data in segments.items()}
    persistent_batch_size = int(cfg.get("persistent_batch_size", 16))
    for split, dataset in datasets.items():
        expert_latents = _persistent_expert_latents(
            tokenizer, dataset, persistent_batch_size, device,
            desc=f"prepare policy {split} latents",
        )
        dataset.set_expert_latents(expert_latents)
    worker_count = max(0, int(cfg.get("num_workers", 0)))
    prefetch_factor = max(1, int(cfg.get("persistent_prefetch_factor", 2)))
    train_sampler = PersistentRandomSampler(datasets["train"], seed + 1)
    loader_kwargs = {
        "batch_size": persistent_batch_size,
        "sampler": train_sampler,
        "num_workers": worker_count,
        "pin_memory": device.type == "cuda",
        "persistent_workers": worker_count > 0,
        "collate_fn": persistent_policy_collate,
    }
    if worker_count > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
    train_loader = DataLoader(datasets["train"], **loader_kwargs)
    metrics = run_dir / "metrics" / f"policy_{method}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metrics.parent.mkdir(parents=True, exist_ok=True)

    model = policy_from_tokenizer(tokenizer).to(device)
    history: list[dict] = []
    best = math.inf
    stale = 0
    start_epoch = 1
    training_state = None
    if bool(cfg.get("resume", True)) and training_checkpoint.exists():
        candidate = torch.load(training_checkpoint, map_location=device, weights_only=True)
        if candidate.get("training_mode") != "deterministic_spatial":
            raise ValueError(
                "existing train-policy state is stochastic or legacy; remove it and "
                "rerun train-policy from epoch 1"
            )
        training_state = candidate
        model.load_state_dict(training_state["state_dict"])
        history = list(training_state.get("history", []))
        best = float(training_state.get("best_selection_loss", math.inf))
        stale = int(training_state.get("stale_epochs", 0))
        start_epoch = int(training_state["epoch"]) + 1
    learning_rate = float(cfg.get("learning_rate", 3e-4))
    if start_epoch > 1:
        learning_rate = float(cfg.get("resume_learning_rate", learning_rate))
    backbone_lr = learning_rate * float(cfg.get("backbone_lr_scale", 0.1))
    backbone = list(model.shared_context.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    heads = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": backbone_lr},
        {"params": heads, "lr": learning_rate},
    ])
    if training_state is not None and "optimizer_state_dict" in training_state:
        optimizer.load_state_dict(training_state["optimizer_state_dict"])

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

    for epoch in range(start_epoch, max_epochs + 1):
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
            _, states = model.shared_context.unroll(frames, return_states=True)
            flat_spatial = model.shared_context.backbone(
                frames.reshape(-1, *frames.shape[2:])
            )
            spatial = flat_spatial.view(*frames.shape[:2], *flat_spatial.shape[1:])
            with torch.no_grad():
                _, reference_states = tokenizer.shared_context.unroll(frames, return_states=True)
            losses = _offline_policy_objective(
                model, states, spatial, reference_states, starts, expert_latents,
                stop_labels, stop_valid, stop_pos_weight=stop_pos_weight,
                stop_weight=stop_weight, context_anchor_weight=context_anchor_weight,
            )
            objective = losses["loss"]
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(objective.detach()) * frames.shape[0]
            seen += frames.shape[0]
            progress.set_postfix(objective=f"{total / max(seen, 1):.4f}")

        validation = _persistent_policy_metrics(
            model, tokenizer, datasets["val"], persistent_batch_size, device,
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
            torch.save(model.checkpoint(), checkpoint)
        else:
            stale += 1
        torch.save({
            "training_mode": "deterministic_spatial",
            "architecture": "deterministic_spatial_policy",
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_selection_loss": best,
            "stale_epochs": stale,
            "history": history,
        }, training_checkpoint)
        partial = {
            "method": method,
            "architecture": "deterministic_spatial_policy",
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
        torch.save(model.checkpoint(), checkpoint)
    from ..models.dynamic_models import load_dynamic_policy
    model = load_dynamic_policy(str(checkpoint), device)
    test = _persistent_policy_metrics(
        model, tokenizer, datasets["test"], persistent_batch_size, device,
        stop_pos_weight=stop_pos_weight,
        stop_threshold=stop_threshold,
        stop_selection_weight=stop_selection_weight,
        desc="test policy",
    )
    result = {
        "method": method,
        "architecture": "deterministic_spatial_policy",
        "best_selection_loss": best,
        "stop_pos_weight": stop_pos_weight,
        "completed_epochs": history[-1]["epoch"] if history else 0,
        "test_agent_episodes": len(datasets["test"]),
        "test": test,
        "history": history,
    }
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
