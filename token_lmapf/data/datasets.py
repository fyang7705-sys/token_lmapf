from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from tqdm.auto import tqdm

from ..core.constants import ACTION_TO_DELTA
from ..core.geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch


class _SamplingRecords(Iterable[dict]):
    """Re-iterable, metadata-only view used by sampler construction."""

    def __init__(self, dataset: "SegmentDataset"):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self) -> Iterator[dict]:
        for index in range(len(self.dataset)):
            yield {"length": int(self.dataset.lengths[index]), "actions": self.dataset.action_key(index)}


class SegmentDataset(Dataset):
    """Random-access NPZ-backed dataset for tokenized segments.

    Dense local-map channels and metadata are pre-extracted by
    ``tool/convert_jsonl_to_npz.py`` into a sibling ``.jsonl.npz`` archive, so
    per-sample access is a numpy slice instead of a JSON text parse.
    """

    def __init__(self, path: str | Path, max_len: int):
        self.path = Path(path)
        self.max_len = int(max_len)
        npz_path = self.path.with_suffix(self.path.suffix + ".npz")
        if not npz_path.exists():
            raise FileNotFoundError(
                f"missing NPZ archive {npz_path}; build it with the generate pipeline "
                "or tool/convert_jsonl_to_npz.py"
            )
        with np.load(npz_path, allow_pickle=False) as cached:
            self.patch = cached["patch"]
            self.distance = cached["distance"]
            self.dynamic = cached["dynamic"]
            self.actions = cached["actions"]
            self.lengths = cached["length"]
            self.goal_delta = cached["goal_delta"]
            self.start_pos = cached["start_pos"]
            self.target = cached["target"]
            self.agent_ids = cached["agent_id"]
            self.t_starts = cached["t_start"]
            self.episode_ids = cached["episode_id"]
            self.semantic_ids = cached["semantic_id"]
            self.geometry_ids = cached["geometry_id"]
            self.map_type_ids = cached["map_type_id"]
            self.semantic_names = cached["semantic_names"]
            self.geometry_names = cached["geometry_names"]
            self.map_type_names = cached["map_type_names"]
        self.action_values = self.actions
        self._episode_maps: dict[str, np.ndarray] | None = None
        self._episode_positions: dict[str, list[np.ndarray]] | None = None
        self._episode_targets: dict[str, list[np.ndarray]] | None = None
        self._decision_frames: set[tuple[str, int, int]] | None = None

    def __getstate__(self) -> dict:
        # DataLoader workers re-load the archive on unpickle instead of copying
        # every dense array through the process boundary.
        return {"path": str(self.path), "max_len": self.max_len}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["path"], state["max_len"])

    def __len__(self) -> int:
        return int(self.lengths.shape[0])

    def record(self, index: int) -> dict:
        length = int(self.lengths[index])
        return {
            "episode_id": str(self.episode_ids[index]),
            "agent_id": int(self.agent_ids[index]),
            "t_start": int(self.t_starts[index]),
            "length": length,
            "actions": [int(action) for action in self.actions[index, :length]],
            "start_pos": [int(value) for value in self.start_pos[index]],
            "target": [int(value) for value in self.target[index]],
            "goal_delta": [int(value) for value in self.goal_delta[index]],
            "semantic": str(self.semantic_names[int(self.semantic_ids[index])]),
            "geometry": str(self.geometry_names[int(self.geometry_ids[index])]),
            "map_type": str(self.map_type_names[int(self.map_type_ids[index])]),
        }

    def _global_maps(self) -> dict[str, np.ndarray]:
        """Load the small per-episode static-map sidecar on demand.

        Segment patches intentionally contain only a local view.  A segment may
        legally continue beyond that view, so offline static-path metrics must
        use the original episode map rather than treating a patch edge as a
        wall.  This cache is used only by evaluation, never by the tokenizer
        input path.
        """
        if self._episode_maps is None:
            split = self.path.stem.rsplit("_", 1)[-1]
            episode_path = self.path.parent / f"episodes_{split}.jsonl"
            if not episode_path.exists():
                self._episode_maps = {}
            else:
                with episode_path.open("r", encoding="utf-8") as handle:
                    self._episode_maps = {
                        str(record["episode_id"]): np.asarray(record["static_map"], dtype=np.uint8)
                        for line in handle
                        if line.strip()
                        for record in (json.loads(line),)
                    }
        return self._episode_maps

    def _position_trajectories(self) -> dict[str, list[np.ndarray]]:
        """Load compact expert positions used to construct causal motion trails."""
        if self._episode_positions is None:
            split = self.path.stem.rsplit("_", 1)[-1]
            episode_path = self.path.parent / f"episodes_{split}.jsonl"
            self._episode_positions = {}
            if episode_path.exists():
                with episode_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        self._episode_positions[str(record["episode_id"])] = [
                            np.asarray(agent["positions"], dtype=np.int16) for agent in record["agents"]
                        ]
        return self._episode_positions

    def _target_trajectories(self) -> dict[str, list[np.ndarray]]:
        """Load per-tick lifelong targets for persistent recurrent training."""
        if self._episode_targets is None:
            split = self.path.stem.rsplit("_", 1)[-1]
            episode_path = self.path.parent / f"episodes_{split}.jsonl"
            self._episode_targets = {}
            if episode_path.exists():
                with episode_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        self._episode_targets[str(record["episode_id"])] = [
                            np.asarray(agent["targets"], dtype=np.int16)
                            for agent in record["agents"]
                        ]
        return self._episode_targets

    def decision_frames(self) -> set[tuple[str, int, int]]:
        """Per-agent expert decision frames: {(episode, agent_id, tick)}.

        One entry per segment start: the tick where that agent's token is
        issued. Used as the stop-head supervision (a tick is a decision frame
        iff the focal agent starts a new segment there), so the learned stop
        timing matches the expert's own re-plan cadence.
        """
        if self._decision_frames is None:
            self._decision_frames = {
                (str(episode), int(agent), int(tick))
                for episode, agent, tick in zip(self.episode_ids, self.agent_ids, self.t_starts)
            }
        return self._decision_frames

    def motion_channel(self, index: int, ticks: int) -> torch.Tensor:
        """Fuse other agents' previous ``ticks`` positions into one channel.

        The newest trail cell has value 1 and older cells decay linearly. The
        channel is centered on the focal agent's current decision position and
        never reads positions at or after the decision tick.
        """
        rows, cols = self.patch[index].shape[-2:]
        output = np.zeros((rows, cols), dtype=np.float32)
        if ticks <= 0:
            return torch.from_numpy(output[None])
        episode = str(self.episode_ids[index])
        trajectories = self._position_trajectories().get(episode)
        if trajectories is None:
            return torch.from_numpy(output[None])
        focal = int(self.agent_ids[index])
        time = int(self.t_starts[index])
        center = tuple(int(value) for value in self.start_pos[index])
        radius_x, radius_y = rows // 2, cols // 2
        for age in range(1, ticks + 1):
            source_time = time - age
            if source_time < 0:
                break
            weight = float(ticks - age + 1) / float(ticks)
            for agent, trajectory in enumerate(trajectories):
                if agent == focal or source_time >= len(trajectory):
                    continue
                x, y = (int(value) for value in trajectory[source_time])
                local_x, local_y = x - center[0] + radius_x, y - center[1] + radius_y
                if 0 <= local_x < rows and 0 <= local_y < cols:
                    output[local_x, local_y] = max(output[local_x, local_y], weight)
        return torch.from_numpy(output[None])

    def static_path_status(self, index: int, actions: list[int]) -> tuple[bool, bool]:
        """Return (in_global_bounds_and_free, did_not_hit_static_obstacle)."""
        record = self.record(index)
        grid = self._global_maps().get(str(record["episode_id"]))
        if grid is None:
            raise RuntimeError(f"missing global static map for episode {record['episode_id']}")
        x, y = record["start_pos"]
        for action in actions:
            dx, dy = ACTION_TO_DELTA[int(action)]
            x, y = x + dx, y + dy
            if not (0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]):
                return False, True
            if grid[x, y] != 0:
                return False, False
        return bool(actions), bool(actions)

    def static_path_valid(self, index: int, actions: list[int]) -> bool:
        """Check actions against the source episode's full static map."""
        return self.static_path_status(index, actions)[0]

    def action_key(self, index: int) -> tuple[int, ...]:
        length = int(self.lengths[index])
        return tuple(int(value) for value in self.action_values[index, :length])

    def iter_sampling_records(self) -> Iterable[dict]:
        """Yield only the fields required to build a weighted sampler."""
        return _SamplingRecords(self)

    def semantic_name(self, index: int) -> str:
        return str(self.semantic_names[int(self.semantic_ids[index])])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        length = int(self.lengths[index])
        actions = np.zeros(self.max_len, dtype=np.int64)
        actions[:length] = self.actions[index, :length].astype(np.int64)
        patch = self.patch[index]
        delta = self.goal_delta[index].astype(np.float32) / max(1.0, float(patch.shape[-1]))
        semantic_id = int(self.semantic_ids[index])
        return {
            "patch": torch.from_numpy(patch[None]),
            "actions": torch.from_numpy(actions),
            "length": torch.tensor(length, dtype=torch.long),
            "goal_delta": torch.from_numpy(np.clip(delta, -2.0, 2.0)),
            "dynamic": torch.from_numpy(self.dynamic[index][None]),
            "distance": torch.from_numpy(self.distance[index][None]),
            "geometry": str(self.geometry_names[int(self.geometry_ids[index])]),
            "semantic": str(self.semantic_names[semantic_id]),
            "semantic_id": torch.tensor(semantic_id, dtype=torch.long),
            "map_type": str(self.map_type_names[int(self.map_type_ids[index])]),
            "index": index,
        }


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


class MMapRecurrentContextDataset(torch.utils.data.Dataset):
    """Recurrent context dataset backed by a shared mmap frame bank."""

    def __init__(self, segments: SegmentDataset, burn_in: int, recurrence: int):
        self.segments, self.burn_in, self.recurrence = segments, int(burn_in), int(recurrence)
        self.cache_dir = segments.path.parent / (segments.path.name + ".context_cache")
        self.cache_dir.mkdir(exist_ok=True)
        self.frame_path = self.cache_dir / "frames.npy"
        self.context_index_path = self.cache_dir / "context_indices.npy"
        self.decode_index_path = self.cache_dir / "decode_indices.npy"
        if not all(path.exists() for path in (
            self.frame_path, self.context_index_path, self.decode_index_path,
        )):
            self._build_cache()
        self.frames = np.load(self.frame_path, mmap_mode="r")
        self.context_indices = np.load(self.context_index_path, mmap_mode="r")
        self.decode_indices = np.load(self.decode_index_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.segments)

    def __getstate__(self):
        return {
            "segments": self.segments, "burn_in": self.burn_in,
            "recurrence": self.recurrence,
        }

    def __setstate__(self, state):
        self.__init__(state["segments"], state["burn_in"], state["recurrence"])

    def _build_cache(self) -> None:
        segments = self.segments
        trajectories = segments._position_trajectories()
        maps = segments._global_maps()
        radius = int(segments.patch.shape[-1] // 2)
        frame_ids: dict[tuple[str, int, int, tuple[int, int]], int] = {}
        frame_bank: list[np.ndarray] = []
        context_indices = np.empty((len(segments), self.burn_in + self.recurrence), dtype=np.int32)
        decode_indices = np.empty((len(segments), segments.max_len), dtype=np.int32)

        fields: dict[tuple[str, tuple[int, int]], np.ndarray] = {}
        def build_frame(episode: str, agent: int, tick: int, target: tuple[int, int]) -> np.ndarray:
            trace = trajectories[episode]
            grid = maps[episode]
            position = tuple(int(v) for v in trace[agent][min(tick, len(trace[agent]) - 1)])
            patch = mark_target_patch(extract_patch(grid, position, radius), position, target, radius)
            dynamic = np.zeros_like(patch, dtype=np.float32)
            for other, other_trace in enumerate(trace):
                if other == agent:
                    continue
                other_position = tuple(int(v) for v in other_trace[min(tick, len(other_trace) - 1)])
                x = other_position[0] - position[0] + radius
                y = other_position[1] - position[1] + radius
                if 0 <= x < patch.shape[0] and 0 <= y < patch.shape[1]:
                    dynamic[x, y] = 1.0
            field_key = (episode, target)
            if field_key not in fields:
                fields[field_key] = distance_field(grid, target)
            guidance = distance_patch_from_field(fields[field_key], position, radius)
            return np.stack((patch, dynamic, guidance)).astype(np.float32)

        def frame_index(episode: str, agent: int, tick: int, target: tuple[int, int]) -> int:
            key = (episode, agent, tick, target)
            index = frame_ids.get(key)
            if index is None:
                index = len(frame_bank)
                frame_ids[key] = index
                frame_bank.append(build_frame(episode, agent, tick, target))
            return index

        for index in tqdm(
            range(len(segments)), total=len(segments),
            desc=f"build context cache ({self.segments.path.stem})", leave=False,
        ):
            episode = str(segments.episode_ids[index])
            agent = int(segments.agent_ids[index])
            now = int(segments.t_starts[index])
            target = tuple(int(v) for v in segments.target[index])
            context_ticks = range(now - self.burn_in - self.recurrence + 1, now + 1)
            decode_ticks = range(now, now + segments.max_len)
            context_indices[index] = [
                frame_index(episode, agent, max(0, tick), target)
                for tick in context_ticks
            ]
            decode_indices[index] = [
                frame_index(episode, agent, tick, target)
                for tick in decode_ticks
            ]
        np.save(self.context_index_path, context_indices)
        np.save(self.decode_index_path, decode_indices)
        bank = np.lib.format.open_memmap(
            self.frame_path, mode="w+", dtype=np.float32,
            shape=(len(frame_bank), *frame_bank[0].shape),
        )
        bank[:] = np.stack(frame_bank)
        del bank

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        item = self.segments[index]
        item["context_sequence"] = torch.from_numpy(
            np.asarray(self.frames[self.context_indices[index]])
        )
        item["decode_frames"] = torch.from_numpy(
            np.asarray(self.frames[self.decode_indices[index]])
        )
        item["burn_in"] = torch.tensor(self.burn_in, dtype=torch.long)
        return item

class PersistentPolicyDataset(torch.utils.data.Dataset):
    """One full expert episode sequence per agent with persistent hidden state."""

    def __init__(self, segments: SegmentDataset):
        self.segments = segments
        self.max_len = int(segments.max_len)
        self._fields: dict[tuple[str, tuple[int, int]], np.ndarray] = {}
        split = segments.path.stem.rsplit("_", 1)[-1]
        persistent_path = segments.path.parent / f"{split}.npy"
        self._persistent_path: Path | None = None
        self._persistent_arrays: np.ndarray | None = None
        if persistent_path.exists():
            self._persistent_path = persistent_path
            self._persistent_arrays = np.load(persistent_path, mmap_mode="r")
            if self._persistent_arrays.dtype.names != (
                "frames", "valid_ticks", "segment_actions", "segment_lengths", "segment_starts"
            ):
                raise ValueError(f"invalid persistent policy file: {persistent_path}")
            self.samples: list[dict[str, torch.Tensor]] = []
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
        if self._persistent_arrays is not None:
            arrays = self._persistent_arrays[index]
            valid = np.asarray(arrays["valid_ticks"], dtype=np.bool_)
            return {
                "frames": torch.from_numpy(np.array(arrays["frames"], copy=True)),
                "segment_actions": torch.from_numpy(
                    np.array(arrays["segment_actions"], dtype=np.int64, copy=True)
                ),
                "segment_lengths": torch.from_numpy(
                    np.array(arrays["segment_lengths"], dtype=np.int64, copy=True)
                ),
                "segment_starts": torch.from_numpy(
                    np.array(arrays["segment_starts"], dtype=np.bool_, copy=True)
                ),
                "stop_labels": torch.from_numpy(
                    np.array(arrays["segment_starts"], dtype=np.float32, copy=True)
                ),
                "stop_valid": torch.from_numpy(valid & (np.arange(valid.shape[0]) > 0)),
            }
        return self.samples[index]

    def set_expert_latents(self, expert_latents: torch.Tensor) -> None:
        first = self.raw_item(0)
        expected = (len(self), first["frames"].shape[0])
        if expert_latents.shape[:2] != expected:
            raise ValueError("persistent policy expert latents have incompatible shape")
        self.expert_latents = expert_latents.cpu()

    def __len__(self) -> int:
        return (
            int(self._persistent_arrays.shape[0])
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
        """Make spawned workers reopen the read-only mmap independently."""
        state = self.__dict__.copy()
        state["expert_latents"] = None
        if self._persistent_path is not None:
            state["_persistent_arrays"] = None
            state["segments"] = None
            state["_fields"] = {}
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self._persistent_path is not None:
            self._persistent_arrays = np.load(self._persistent_path, mmap_mode="r")

    def training_indices(self, seed: int) -> np.ndarray:
        """Return an epoch-seeded permutation of persistent samples."""
        rng = np.random.default_rng(int(seed))
        return rng.permutation(len(self)).astype(np.int64, copy=False)


class PersistentRandomSampler(Sampler[int]):
    """Epoch-seeded random sampler for persistent NPY data."""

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
