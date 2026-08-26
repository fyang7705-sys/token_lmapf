from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from ..core.constants import ACTION_TO_DELTA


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


class TokenPolicyDataset(Dataset):
    """Natural Event supervision augmented with strictly causal token history.

    Only compact event metadata is scanned at construction. Dense patches stay
    in SegmentDataset's indexed JSONL store and are decoded on demand.
    """

    def __init__(
        self,
        segments: SegmentDataset,
        labels: torch.Tensor,
        history_length: int = 4,
        motion_history_ticks: int = 0,
    ):
        if len(segments) != len(labels):
            raise ValueError("segment and label counts differ")
        self.segments = segments
        self.labels = labels.long().cpu()
        self.history_length = int(history_length)
        self.motion_history_ticks = int(motion_history_ticks)
        if self.history_length < 0:
            raise ValueError("history_length must be non-negative")
        self.history_indices, self.metadata = self._build_history_index()

    def _build_history_index(self) -> tuple[np.ndarray, np.ndarray]:
        groups: dict[tuple[str, int], list[tuple[int, int, int, tuple[int, int]]]] = {}
        metadata = np.zeros((len(self.segments), 6), dtype=np.float32)
        for index in range(len(self.segments)):
            record = self.segments.record(index)
            length = min(int(record.get("length", len(record["actions"]))), self.segments.max_len)
            goal = tuple(int(value) for value in record["target"])
            groups.setdefault((str(record["episode_id"]), int(record["agent_id"])), []).append(
                (int(record["t_start"]), length, index, goal)
            )
            dx, dy = (int(value) for value in record["goal_delta"])
            end_dx, end_dy = dx, dy
            for action in record["actions"][:length]:
                step_x, step_y = ACTION_TO_DELTA[int(action)]
                end_dx -= step_x
                end_dy -= step_y
            progress = (abs(dx) + abs(dy) - abs(end_dx) - abs(end_dy)) / max(1, self.segments.max_len)
            # planned length, executed length, goal progress, completed,
            # interrupted, fallback-or-pushed. Expert Event records complete.
            metadata[index] = (length / self.segments.max_len, length / self.segments.max_len, progress, 1.0, 0.0, 0.0)

        history = np.full((len(self.segments), self.history_length), -1, dtype=np.int64)
        for events in groups.values():
            events.sort(key=lambda item: item[0])
            valid: list[int] = []
            previous_end: int | None = None
            previous_goal: tuple[int, int] | None = None
            for start, length, index, goal in events:
                continuous = previous_end == start and previous_goal == goal
                if not continuous:
                    valid.clear()
                if self.history_length:
                    selected = valid[-self.history_length :]
                    history[index, self.history_length - len(selected) :] = selected
                valid.append(index)
                previous_end, previous_goal = start + length, goal
        return history, metadata

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        item = self.segments[index]
        item["token"] = self.labels[index]
        item["motion"] = self.segments.motion_channel(index, self.motion_history_ticks)
        channels = 4 if self.motion_history_ticks > 0 else 3
        if self.history_length:
            indices = self.history_indices[index]
            mask = indices < 0
            patch_shape = item["patch"].shape[-2:]
            history_patches = torch.zeros((self.history_length, channels, *patch_shape), dtype=torch.float32)
            history_codes = torch.zeros(self.history_length, dtype=torch.long)
            history_metadata = torch.zeros((self.history_length, 6), dtype=torch.float32)
            for slot, history_index in enumerate(indices.tolist()):
                if history_index < 0:
                    continue
                source = self.segments[int(history_index)]
                parts = [source["patch"], source["dynamic"]]
                if self.motion_history_ticks > 0:
                    parts.append(self.segments.motion_channel(int(history_index), self.motion_history_ticks))
                parts.append(source["distance"])
                history_patches[slot] = torch.cat(parts, dim=0)
                history_codes[slot] = self.labels[int(history_index)]
                history_metadata[slot] = torch.from_numpy(self.metadata[int(history_index)])
            item["history_patches"] = history_patches
            item["history_codes"] = history_codes
            item["history_metadata"] = history_metadata
            item["history_mask"] = torch.from_numpy(mask)
        else:
            item["history_patches"] = torch.zeros((0, channels, *item["patch"].shape[-2:]), dtype=torch.float32)
            item["history_codes"] = torch.zeros(0, dtype=torch.long)
            item["history_metadata"] = torch.zeros((0, 6), dtype=torch.float32)
            item["history_mask"] = torch.zeros(0, dtype=torch.bool)
        return item
