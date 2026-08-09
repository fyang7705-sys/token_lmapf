from __future__ import annotations

import json
from array import array
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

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
        delta = np.asarray(record["goal_delta"], dtype=np.float32) / max(1.0, float(patch.shape[-1]))
        return {
            "patch": torch.from_numpy(patch[None]),
            "actions": torch.from_numpy(actions),
            "length": torch.tensor(length, dtype=torch.long),
            "goal_delta": torch.from_numpy(np.clip(delta, -2.0, 2.0)),
            "dynamic": torch.from_numpy(np.asarray(record.get("local_dynamic", np.zeros((2, *patch.shape))), dtype=np.float32)),
            "route": torch.from_numpy(np.asarray(record.get("local_route", np.zeros_like(patch)), dtype=np.float32))[None],
            "distance": torch.from_numpy(np.asarray(record.get("local_distance", np.zeros_like(patch)), dtype=np.float32))[None],
            "geometry": record["geometry"],
            "semantic": record.get("semantic", "mixed_motion"),
            "semantic_id": torch.tensor(SEMANTIC_TO_ID.get(record.get("semantic", "mixed_motion"), SEMANTIC_TO_ID["mixed_motion"]), dtype=torch.long),
            "map_type": record["map_type"],
            "index": index,
        }


class TokenPolicyDataset(Dataset):
    def __init__(self, segments: SegmentDataset, labels: torch.Tensor):
        if len(segments) != len(labels):
            raise ValueError("segment and label counts differ")
        self.segments = segments
        self.labels = labels.long().cpu()

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        item = self.segments[index]
        item["token"] = self.labels[index]
        return item
