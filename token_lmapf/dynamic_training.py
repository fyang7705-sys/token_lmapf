from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler
from tqdm.auto import tqdm

from .datasets import SegmentDataset
from .dynamic_models import (
    DynamicDualVQVAE,
    DynamicTokenizerConfig,
    RecurrentDualTokenPolicy,
    gaussian_kl_expert_to_policy,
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
            self.posterior_mean: torch.Tensor | None = None
            self.posterior_logvar: torch.Tensor | None = None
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
                    self.posterior_mean: torch.Tensor | None = None
                    self.posterior_logvar: torch.Tensor | None = None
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
            self.posterior_mean: torch.Tensor | None = None
            self.posterior_logvar: torch.Tensor | None = None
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
        self.posterior_mean: torch.Tensor | None = None
        self.posterior_logvar: torch.Tensor | None = None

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

    def set_expert_distribution(
        self, posterior_mean: torch.Tensor, posterior_logvar: torch.Tensor,
    ) -> None:
        first = self.raw_item(0)
        expected = (len(self), first["frames"].shape[0])
        if posterior_mean.shape[:2] != expected or posterior_logvar.shape != posterior_mean.shape:
            raise ValueError("persistent policy posterior tensors have incompatible shapes")
        self.posterior_mean = posterior_mean.cpu()
        self.posterior_logvar = posterior_logvar.cpu()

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
        if self.posterior_mean is not None:
            item["posterior_mean"] = self.posterior_mean[index]
            item["posterior_logvar"] = self.posterior_logvar[index]
        item["index"] = torch.tensor(index, dtype=torch.long)
        return item

    def __getstate__(self):
        """Make spawned DataLoader workers reopen their own archive lazily."""
        state = self.__dict__.copy()
        state["_persistent_archive"] = None
        state["_persistent_chunk_cache"] = {}
        state["posterior_mean"] = None
        state["posterior_logvar"] = None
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
    reference_states: torch.Tensor,
    segment_starts: torch.Tensor,
    expert_means: torch.Tensor,
    expert_logvars: torch.Tensor,
    stop_labels: torch.Tensor,
    stop_valid: torch.Tensor,
    *,
    stop_pos_weight: float,
    stop_weight: float = 0.5,
    context_anchor_weight: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Pure offline train-policy loss; intentionally has no action input."""
    policy_means = model.latent_mean_head(states)
    policy_logstds = model.latent_logstd_head(states).clamp(-4.0, 2.0)
    latent_kl = gaussian_kl_expert_to_policy(
        expert_means[segment_starts], expert_logvars[segment_starts],
        policy_means[segment_starts], policy_logstds[segment_starts],
    ).sum(-1).mean()
    stop_logits = model.stop_head(states).squeeze(-1)
    stop_loss = F.binary_cross_entropy_with_logits(
        stop_logits[stop_valid], stop_labels[stop_valid],
        pos_weight=torch.tensor(float(stop_pos_weight), device=states.device),
    )
    context_anchor = F.mse_loss(states, reference_states)
    return {
        "loss": latent_kl + float(stop_weight) * stop_loss
        + float(context_anchor_weight) * context_anchor,
        "latent_kl": latent_kl,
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
        mean, _, _, _ = tokenizer.encode(
            patch, distance, actions, lengths, dynamic,
            context_sequence=batch["context_sequence"].to(device), burn_in=int(batch["burn_in"][0]),
        )
        output.append(mean.cpu())
    return torch.cat(output)


@torch.no_grad()
def _persistent_expert_distributions(
    tokenizer: DynamicDualVQVAE,
    dataset: PersistentPolicyDataset,
    batch_size: int,
    device: torch.device,
    *,
    desc: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode each complete expert segment as a posterior diagonal Gaussian."""
    tokenizer.eval()
    steps = dataset.raw_item(0)["frames"].shape[0]
    means = torch.zeros(len(dataset), steps, tokenizer.config.cvae_latent_dim)
    logvars = torch.zeros_like(means)
    starts = range(0, len(dataset), int(batch_size))
    if desc is not None:
        starts = tqdm(starts, total=math.ceil(len(dataset) / int(batch_size)), desc=desc, leave=False)
    for lo in starts:
        indices = range(lo, min(lo + int(batch_size), len(dataset)))
        items = [dataset.raw_item(index) for index in indices]
        frames = torch.stack([item["frames"] for item in items]).to(device)
        actions = torch.stack([item["segment_actions"] for item in items]).to(device)
        lengths = torch.stack([item["segment_lengths"] for item in items]).to(device)
        _, states = tokenizer.shared_context.unroll(frames, return_states=True)
        starts = torch.nonzero(lengths > 0)
        batch_means = torch.zeros(len(indices), steps, tokenizer.config.cvae_latent_dim, device=device)
        batch_logvars = torch.zeros_like(batch_means)
        if len(starts):
            context = states[starts[:, 0], starts[:, 1]]
            segment_actions = actions[starts[:, 0], starts[:, 1]]
            segment_lengths = lengths[starts[:, 0], starts[:, 1]]
            mean, logvar = tokenizer.cvae_encoder(context, segment_actions, segment_lengths)
            batch_means[starts[:, 0], starts[:, 1]] = mean
            batch_logvars[starts[:, 0], starts[:, 1]] = logvar
        means[lo : lo + len(indices)] = batch_means.cpu()
        logvars[lo : lo + len(indices)] = batch_logvars.cpu()
    return means, logvars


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
    stop_selection_weight: float = 0.1,
    epsilon_seed: int = 91_337,
    desc: str | None = None,
) -> dict[str, float]:
    """Evaluate posterior matching and sampled decoding with fixed epsilon."""
    model.eval(); tokenizer.eval()
    kl_sum = mean_mse_sum = mean_cos_sum = 0.0
    expert_std_sum = policy_std_sum = sample_norm_sum = 0.0
    segment_count = action_total = action_correct = first_correct = exact = endpoint_correct = 0
    stop_loss_sum = stop_total = stop_correct = stop_tp = stop_fp = stop_fn = 0
    predicted_durations: list[int] = []
    expert_durations: list[int] = []
    deltas = torch.tensor([ACTION_TO_DELTA[i] for i in range(len(ACTION_TO_DELTA))], device=device)
    generator = torch.Generator(device=device).manual_seed(int(epsilon_seed))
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
            if dataset.posterior_mean is None or dataset.posterior_logvar is None:
                raise ValueError("expert posterior distribution was not prepared")
            expert_means = dataset.posterior_mean[lo : lo + len(indices)].to(device)
            expert_logvars = dataset.posterior_logvar[lo : lo + len(indices)].to(device)
            _, states = model.shared_context.unroll(frames, return_states=True)
            policy_means = model.latent_mean_head(states)
            policy_logstds = model.latent_logstd_head(states).clamp(-4.0, 2.0)
            decoder_spatial, decoder_states = _frozen_decoder_trajectory(tokenizer, frames)
            start_rows = torch.nonzero(starts)
            policy_mean = policy_means[start_rows[:, 0], start_rows[:, 1]]
            policy_logstd = policy_logstds[start_rows[:, 0], start_rows[:, 1]]
            expert_mean = expert_means[start_rows[:, 0], start_rows[:, 1]]
            expert_logvar = expert_logvars[start_rows[:, 0], start_rows[:, 1]]
            kl_sum += float(gaussian_kl_expert_to_policy(
                expert_mean, expert_logvar, policy_mean, policy_logstd,
            ).sum(-1).sum())
            mean_mse_sum += float((policy_mean - expert_mean).square().mean(-1).sum())
            mean_cos_sum += float(F.cosine_similarity(policy_mean, expert_mean, dim=-1).sum())
            expert_std_sum += float((0.5 * expert_logvar).exp().mean(-1).sum())
            policy_std_sum += float(policy_logstd.exp().mean(-1).sum())
            segment_count += int(len(start_rows))
            epsilon = torch.randn(
                policy_mean.shape, device=device, dtype=policy_mean.dtype, generator=generator,
            )
            sampled_start = policy_mean + policy_logstd.exp() * epsilon
            sample_norm_sum += float(sampled_start.norm(dim=-1).sum())
            sampled_sequence_latents = policy_means.clone()
            sampled_sequence_latents[start_rows[:, 0], start_rows[:, 1]] = sampled_start
            logits, start_rows, segment_lengths, mask = _persistent_behavior_logits(
                tokenizer, decoder_spatial, decoder_states,
                sampled_sequence_latents, starts, lengths,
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
            hard = valid_logits > 0
            target = valid_labels > 0.5
            stop_total += int(target.numel())
            stop_correct += int((hard == target).sum())
            stop_tp += int((hard & target).sum())
            stop_fp += int((hard & ~target).sum())
            stop_fn += int((~hard & target).sum())
            for batch_index in range(frames.shape[0]):
                duration = 0
                for tick in range(frames.shape[1]):
                    if tick > 0 and bool(stop_logits[batch_index, tick] > 0):
                        if duration:
                            predicted_durations.append(duration)
                        duration = 0
                    duration += 1
                if duration:
                    predicted_durations.append(duration)
    distribution_kl = kl_sum / max(segment_count, 1)
    precision = stop_tp / max(stop_tp + stop_fp, 1)
    recall = stop_tp / max(stop_tp + stop_fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    true_negative = stop_total - stop_tp - stop_fp - stop_fn
    specificity = true_negative / max(true_negative + stop_fp, 1)
    stop_bce = stop_loss_sum / max(stop_total, 1)
    return {
        "distribution_kl": distribution_kl,
        "mean_mse": mean_mse_sum / max(segment_count, 1),
        "mean_cosine": mean_cos_sum / max(segment_count, 1),
        "teacher_std": expert_std_sum / max(segment_count, 1),
        "policy_std": policy_std_sum / max(segment_count, 1),
        "sample_norm": sample_norm_sum / max(segment_count, 1),
        "sampled_action_accuracy": action_correct / max(action_total, 1),
        "sampled_exact_segment_accuracy": exact / max(segment_count, 1),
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
        "selection_loss": distribution_kl + float(stop_selection_weight) * stop_bce,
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
        predicted_latent, _, _, _ = model(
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
        if header.get("training_mode") != "persistent_gaussian_v1":
            raise ValueError(
                "existing train-policy state is mean-only or experimental; remove it and "
                "rerun train-policy from epoch 1"
            )
    elif bool(cfg.get("resume", True)) and checkpoint.exists():
        header = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if header.get("architecture") != "dynamic_dual_gaussian_policy":
            raise ValueError(
                "existing policy checkpoint is mean-only; remove it and rerun train-policy"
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
        expert_mean, expert_logvar = _persistent_expert_distributions(
            tokenizer, dataset, persistent_batch_size, device,
            desc=f"prepare policy {split} posteriors",
        )
        dataset.set_expert_distribution(expert_mean, expert_logvar)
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

    model = policy_from_tokenizer(tokenizer, float(cfg.get("dropout", .1))).to(device)
    history: list[dict] = []
    best = math.inf
    stale = 0
    start_epoch = 1
    training_state = None
    if bool(cfg.get("resume", True)) and training_checkpoint.exists():
        candidate = torch.load(training_checkpoint, map_location=device, weights_only=True)
        if candidate.get("training_mode") != "persistent_gaussian_v1":
            raise ValueError(
                "existing train-policy state is mean-only or experimental; remove it and "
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
    configured_stop_pos_weight = cfg.get("stop_pos_weight", "auto")
    stop_pos_weight = (
        _persistent_stop_pos_weight(datasets["train"])
        if str(configured_stop_pos_weight).lower() == "auto"
        else float(configured_stop_pos_weight)
    )
    context_anchor_weight = float(cfg.get("context_anchor_weight", 0.01))
    stop_selection_weight = float(cfg.get("stop_selection_weight", 0.1))
    validation_epsilon_seed = int(cfg.get("validation_epsilon_seed", seed + 91_337))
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
            assert datasets["train"].posterior_mean is not None
            assert datasets["train"].posterior_logvar is not None
            expert_means = datasets["train"].posterior_mean[indices].to(
                device, non_blocking=device.type == "cuda"
            )
            expert_logvars = datasets["train"].posterior_logvar[indices].to(
                device, non_blocking=device.type == "cuda"
            )
            starts = batch["segment_starts"].to(device, non_blocking=device.type == "cuda")
            stop_labels = batch["stop_labels"].to(device, non_blocking=device.type == "cuda")
            stop_valid = batch["stop_valid"].to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            _, states = model.shared_context.unroll(frames, return_states=True)
            with torch.no_grad():
                _, reference_states = tokenizer.shared_context.unroll(frames, return_states=True)
            losses = _offline_policy_objective(
                model, states, reference_states, starts, expert_means, expert_logvars,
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
            stop_selection_weight=stop_selection_weight,
            epsilon_seed=validation_epsilon_seed,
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
            "val_distribution_kl": row["val_distribution_kl"],
            "val_mean_mse": row["val_mean_mse"],
            "val_mean_cosine": row["val_mean_cosine"],
            "val_teacher_std": row["val_teacher_std"],
            "val_policy_std": row["val_policy_std"],
            "val_sample_norm": row["val_sample_norm"],
            "val_sampled_action_accuracy": row["val_sampled_action_accuracy"],
            "val_sampled_exact_segment_accuracy": row["val_sampled_exact_segment_accuracy"],
            "val_stop_bce": row["val_stop_bce"],
            "val_stop_f1": row["val_stop_f1"],
            "val_stop_balanced_accuracy": row["val_stop_balanced_accuracy"],
            "val_predicted_mean_duration": row["val_predicted_mean_duration"],
            "val_expert_mean_duration": row["val_expert_mean_duration"],
            "stop_pos_weight": stop_pos_weight,
        }))
        if validation["selection_loss"] < best - min_delta:
            best = validation["selection_loss"]
            stale = 0
            torch.save(model.checkpoint(), checkpoint)
        else:
            stale += 1
        torch.save({
            "training_mode": "persistent_gaussian_v1",
            "architecture": "dynamic_dual_gaussian_policy",
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_selection_loss": best,
            "stale_epochs": stale,
            "history": history,
        }, training_checkpoint)
        partial = {
            "method": method,
            "architecture": "dynamic_dual_gaussian_policy",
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
    from .dynamic_models import load_dynamic_policy
    model = load_dynamic_policy(str(checkpoint), device)
    test = _persistent_policy_metrics(
        model, tokenizer, datasets["test"], persistent_batch_size, device,
        stop_pos_weight=stop_pos_weight,
        stop_selection_weight=stop_selection_weight,
        epsilon_seed=validation_epsilon_seed,
        desc="test policy",
    )
    result = {
        "method": method,
        "architecture": "dynamic_dual_gaussian_policy",
        "best_selection_loss": best,
        "stop_pos_weight": stop_pos_weight,
        "completed_epochs": history[-1]["epoch"] if history else 0,
        "test_agent_episodes": len(datasets["test"]),
        "test": test,
        "history": history,
    }
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
