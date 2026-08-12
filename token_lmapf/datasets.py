from __future__ import annotations

import json
from array import array
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import ACTION_TO_DELTA
from .data import SEMANTIC_NAMES, SEMANTIC_TO_ID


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
    """Random-access JSONL dataset without retaining decoded samples in RAM.

    Segment JSON contains several dense local-map channels.  Decoding the
    entire file into Python dicts multiplies its on-disk size many times over,
    particularly for ``event_prefix``.  We retain just a compact byte-offset
    index and the small fields needed by the samplers; a full JSON record is
    decoded only when a batch requests it.
    """

    def __init__(self, path: str | Path, max_len: int):
        self.path = Path(path)
        self.max_len = int(max_len)
        self._handle = None
        self.offsets, self.lengths, self.action_values, self.semantic_ids = self._load_or_build_index()
        self._episode_maps: dict[str, np.ndarray] | None = None

    @property
    def _index_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".index.npz")

    def _load_or_build_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        source_stat = self.path.stat()
        index_path = self._index_path
        if index_path.exists():
            try:
                with np.load(index_path, allow_pickle=False) as cached:
                    if (
                        int(cached["source_size"]) == source_stat.st_size
                        and int(cached["source_mtime_ns"]) == source_stat.st_mtime_ns
                        and int(cached["max_len"]) == self.max_len
                    ):
                        return (
                            cached["offsets"],
                            cached["lengths"],
                            cached["action_values"],
                            cached["semantic_ids"],
                        )
            except (KeyError, OSError, ValueError):
                # A partially written or stale cache is harmless: rebuild it.
                pass

        offsets = array("Q")
        lengths = array("B")
        actions = array("b")
        semantics = array("B")
        with self.path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                record = json.loads(line)
                action_sequence = [int(action) for action in record["actions"][: self.max_len]]
                offsets.append(offset)
                lengths.append(min(int(record.get("length", len(action_sequence))), self.max_len))
                actions.extend(action_sequence)
                actions.extend([-1] * (self.max_len - len(action_sequence)))
                semantics.append(SEMANTIC_TO_ID.get(record.get("semantic", "mixed_motion"), SEMANTIC_TO_ID["mixed_motion"]))

        count = len(offsets)
        arrays = (
            np.asarray(offsets, dtype=np.uint64),
            np.asarray(lengths, dtype=np.uint8),
            np.asarray(actions, dtype=np.int8).reshape(count, self.max_len),
            np.asarray(semantics, dtype=np.uint8),
        )
        temporary = index_path.with_name(index_path.name + ".tmp.npz")
        try:
            np.savez_compressed(
                temporary,
                offsets=arrays[0],
                lengths=arrays[1],
                action_values=arrays[2],
                semantic_ids=arrays[3],
                source_size=np.asarray(source_stat.st_size, dtype=np.int64),
                source_mtime_ns=np.asarray(source_stat.st_mtime_ns, dtype=np.int64),
                max_len=np.asarray(self.max_len, dtype=np.int32),
            )
            temporary.replace(index_path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return arrays

    def _file_handle(self):
        if self._handle is None or self._handle.closed:
            self._handle = self.path.open("rb")
        return self._handle

    def __getstate__(self):
        state = self.__dict__.copy()
        # Future DataLoader worker processes must open their own descriptor.
        state["_handle"] = None
        return state

    def __del__(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.close()

    def __len__(self) -> int:
        return len(self.offsets)

    def record(self, index: int) -> dict:
        handle = self._file_handle()
        handle.seek(int(self.offsets[index]))
        return json.loads(handle.readline())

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

    def static_path_status(self, index: int, actions: list[int]) -> tuple[bool, bool]:
        """Return (in_global_bounds_and_free, did_not_hit_static_obstacle)."""
        record = self.record(index)
        grid = self._global_maps().get(str(record["episode_id"]))
        if grid is None:
            raise RuntimeError(f"missing global static map for episode {record['episode_id']}")
        x, y = (int(value) for value in record["start_pos"])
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
        return SEMANTIC_NAMES[int(self.semantic_ids[index])]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        record = self.record(index)
        actions = np.zeros(self.max_len, dtype=np.int64)
        length = min(len(record["actions"]), self.max_len)
        actions[:length] = np.asarray(record["actions"][:length], dtype=np.int64)
        patch = np.asarray(record["local_static_patch"], dtype=np.float32)
        dynamic = np.asarray(record["local_dynamic"], dtype=np.float32)
        delta = np.asarray(record["goal_delta"], dtype=np.float32) / max(1.0, float(patch.shape[-1]))
        return {
            "patch": torch.from_numpy(patch[None]),
            "actions": torch.from_numpy(actions),
            "length": torch.tensor(length, dtype=torch.long),
            "goal_delta": torch.from_numpy(np.clip(delta, -2.0, 2.0)),
            "dynamic": torch.from_numpy(dynamic[None]),
            "distance": torch.from_numpy(np.asarray(record.get("local_distance", np.zeros_like(patch)), dtype=np.float32))[None],
            "geometry": record["geometry"],
            "semantic": record.get("semantic", "mixed_motion"),
            "semantic_id": torch.tensor(SEMANTIC_TO_ID.get(record.get("semantic", "mixed_motion"), SEMANTIC_TO_ID["mixed_motion"]), dtype=torch.long),
            "map_type": record["map_type"],
            "index": index,
        }


class TokenPolicyDataset(Dataset):
    """Natural Event supervision augmented with strictly causal token history.

    Only compact event metadata is scanned at construction. Dense patches stay
    in SegmentDataset's indexed JSONL store and are decoded on demand.
    """

    def __init__(self, segments: SegmentDataset, labels: torch.Tensor, history_length: int = 4):
        if len(segments) != len(labels):
            raise ValueError("segment and label counts differ")
        self.segments = segments
        self.labels = labels.long().cpu()
        self.history_length = int(history_length)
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
        if self.history_length:
            indices = self.history_indices[index]
            mask = indices < 0
            patch_shape = item["patch"].shape[-2:]
            history_patches = torch.zeros((self.history_length, 3, *patch_shape), dtype=torch.float32)
            history_codes = torch.zeros(self.history_length, dtype=torch.long)
            history_metadata = torch.zeros((self.history_length, 6), dtype=torch.float32)
            for slot, history_index in enumerate(indices.tolist()):
                if history_index < 0:
                    continue
                source = self.segments[int(history_index)]
                history_patches[slot] = torch.cat([source["patch"], source["dynamic"], source["distance"]], dim=0)
                history_codes[slot] = self.labels[int(history_index)]
                history_metadata[slot] = torch.from_numpy(self.metadata[int(history_index)])
            item["history_patches"] = history_patches
            item["history_codes"] = history_codes
            item["history_metadata"] = history_metadata
            item["history_mask"] = torch.from_numpy(mask)
        else:
            item["history_patches"] = torch.zeros((0, 3, *item["patch"].shape[-2:]), dtype=torch.float32)
            item["history_codes"] = torch.zeros(0, dtype=torch.long)
            item["history_metadata"] = torch.zeros((0, 6), dtype=torch.float32)
            item["history_mask"] = torch.zeros(0, dtype=torch.bool)
        return item
