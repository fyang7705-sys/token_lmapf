"""Pre-extract segmented JSONL training data into compact NPZ archives.

Segment JSONL records carry dense 11x11 local-map channels as nested JSON
lists.  ``json.loads`` of those lines inside every
``SegmentDataset.__getitem__`` is the dominant CPU cost of tokenizer training,
keeping the GPU idle between small-model steps.  This module converts each
``segments_*.jsonl`` file once into a sibling ``.npz`` archive of contiguous
numpy arrays, so training can read slices instead of re-parsing text.

The NPZ stores a superset of the fields consumed by the training path
(``__getitem__``) and by the ``record()`` consumers (policy history building,
diagnostics, codebook profiles, static-path checks), so it can later back an
NPZ-backed ``SegmentDataset`` without losing any metadata.

Usage
-----
CLI::

    python tool/convert_jsonl_to_npz.py --data-dir runs/<run>/data
    python tool/convert_jsonl_to_npz.py --input foo.jsonl --max-len 8

API (used by ``generate`` via path-based import)::

    convert_data_dir(Path("runs/<run>/data"), max_len=8)

The ``generate`` pipeline calls :func:`convert_data_dir` automatically after
writing the segment files, so no manual conversion step is needed.
"""

from __future__ import annotations

import argparse
import json
import time
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from token_lmapf.core.geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch

FORMAT_VERSION = 2
PERSISTENT_POLICY_FORMAT_VERSION = 1
PERSISTENT_POLICY_CHUNK_SIZE = 256

# Canonical vocabularies.  The semantic order MUST match
# ``token_lmapf/data.py: SEMANTIC_NAMES`` because tokenizer training uses
# ``semantic_id`` as the fixed ``semantic_head`` target.  Geometry ids follow
# the ``geometry_label`` outputs.  Names arrays are stored in the NPZ so a
# loader never depends on this module's constants.
_SEMANTIC_NAMES = ("wait", "straight_open", "wall_follow_straight", "corridor_straight", "turn", "mixed_motion")
_SEMANTIC_TO_ID = {name: index for index, name in enumerate(_SEMANTIC_NAMES)}
_GEOMETRY_NAMES = ("dead_end", "corridor", "corner", "junction")
_GEOMETRY_TO_ID = {name: index for index, name in enumerate(_GEOMETRY_NAMES)}


def _count_nonempty_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def convert_jsonl_to_npz(jsonl_path: Path, max_len: int, force: bool = False) -> Path:
    """Convert one segments JSONL file to a sibling ``.npz`` archive.

    A stale archive (different source size/mtime, max_len, or format version)
    is rebuilt automatically.  Returns the NPZ path.
    """
    jsonl_path = Path(jsonl_path)
    max_len = int(max_len)
    output_path = jsonl_path.with_suffix(jsonl_path.suffix + ".npz")

    source_stat = jsonl_path.stat()
    if output_path.exists() and not force:
        try:
            with np.load(output_path, allow_pickle=False) as cached:
                fresh = (
                    int(cached["format_version"]) == FORMAT_VERSION
                    and int(cached["max_len"]) == max_len
                    and int(cached["source_size"]) == source_stat.st_size
                    and int(cached["source_mtime_ns"]) == source_stat.st_mtime_ns
                    and int(cached["count"]) > 0
                )
        except (KeyError, OSError, ValueError):
            fresh = False
        if fresh:
            return output_path

    start = time.perf_counter()
    count = _count_nonempty_lines(jsonl_path)
    if count == 0:
        raise ValueError(f"no non-empty records in {jsonl_path}")

    # Preallocate the dense numeric arrays after a cheap line-count pass so a
    # ~1 GB JSONL is never materialized into Python dicts all at once.
    patch = np.empty((count, 0, 0), dtype=np.float32)
    distance = np.empty((count, 0, 0), dtype=np.float32)
    dynamic = np.empty((count, 0, 0), dtype=np.float32)
    actions = np.full((count, max_len), -1, dtype=np.int8)
    lengths = np.empty(count, dtype=np.uint8)
    goal_delta = np.empty((count, 2), dtype=np.int32)
    start_pos = np.empty((count, 2), dtype=np.int32)
    target = np.empty((count, 2), dtype=np.int32)
    agent_ids = np.empty(count, dtype=np.int32)
    t_starts = np.empty(count, dtype=np.int32)
    episode_ids: list[str] = []
    semantics: list[str] = []
    geometries: list[str] = []
    map_types: list[str] = []

    row = 0
    height = width = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            length = min(int(record.get("length", len(record["actions"]))), max_len)
            patch_i = np.asarray(record["local_static_patch"], dtype=np.float32)
            distance_i = np.asarray(record.get("local_distance", np.zeros_like(patch_i)), dtype=np.float32)
            dynamic_i = np.asarray(record["local_dynamic"], dtype=np.float32)
            if row == 0:
                height, width = patch_i.shape
                patch = np.empty((count, height, width), dtype=np.float32)
                distance = np.empty((count, height, width), dtype=np.float32)
                dynamic = np.empty((count, height, width), dtype=np.float32)
            elif patch_i.shape != (height, width) or distance_i.shape != (height, width) or dynamic_i.shape != (height, width):
                raise ValueError(f"inconsistent patch shape at row {row} of {jsonl_path}")

            patch[row] = patch_i
            distance[row] = distance_i
            dynamic[row] = dynamic_i
            actions[row, :length] = np.asarray(record["actions"][:length], dtype=np.int8)
            lengths[row] = length
            goal_delta[row] = [int(value) for value in record["goal_delta"]]
            start_pos[row] = [int(value) for value in record["start_pos"]]
            target[row] = [int(value) for value in record["target"]]
            agent_ids[row] = int(record["agent_id"])
            t_starts[row] = int(record["t_start"])
            episode_ids.append(str(record["episode_id"]))
            semantics.append(str(record.get("semantic", "mixed_motion")))
            geometries.append(str(record.get("geometry", "corridor")))
            map_types.append(str(record.get("map_type", "pogema")))
            row += 1

    map_type_names = sorted(set(map_types))
    semantic_id = np.asarray([_SEMANTIC_TO_ID.get(name, _SEMANTIC_TO_ID["mixed_motion"]) for name in semantics], dtype=np.uint8)
    geometry_id = np.asarray([_GEOMETRY_TO_ID.get(name, _GEOMETRY_TO_ID["corridor"]) for name in geometries], dtype=np.uint8)
    map_type_id = np.asarray([map_type_names.index(name) for name in map_types], dtype=np.uint8)

    temporary = output_path.with_name(output_path.name + ".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            patch=patch,
            distance=distance,
            dynamic=dynamic,
            actions=actions,
            length=lengths,
            goal_delta=goal_delta,
            start_pos=start_pos,
            target=target,
            agent_id=agent_ids,
            t_start=t_starts,
            episode_id=np.asarray(episode_ids),
            semantic_id=semantic_id,
            geometry_id=geometry_id,
            map_type_id=map_type_id,
            semantic_names=np.asarray(_SEMANTIC_NAMES),
            geometry_names=np.asarray(_GEOMETRY_NAMES),
            map_type_names=np.asarray(map_type_names),
            max_len=np.asarray(max_len, dtype=np.int32),
            count=np.asarray(count, dtype=np.int64),
            source_size=np.asarray(source_stat.st_size, dtype=np.int64),
            source_mtime_ns=np.asarray(source_stat.st_mtime_ns, dtype=np.int64),
            format_version=np.asarray(FORMAT_VERSION, dtype=np.int32),
        )
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    elapsed = time.perf_counter() - start
    print(f"converted {jsonl_path.name}: {count} records -> {output_path.name} ({elapsed:.1f}s)")
    return output_path


def convert_data_dir(data_dir: Path, max_len: int, force: bool = False) -> list[Path]:
    """Convert every ``segments_*.jsonl`` under ``data_dir`` to NPZ archives."""
    data_dir = Path(data_dir)
    converted = []
    for jsonl_path in sorted(data_dir.glob("segments_*.jsonl")):
        converted.append(convert_jsonl_to_npz(jsonl_path, max_len, force=force))
    return converted


def _persistent_episode_arrays(payload: dict) -> tuple[int, dict[str, np.ndarray]]:
    """Vectorized one-episode persistent frames; safe to execute in workers."""
    episode = payload["episode"]
    labels = payload["labels"]
    max_len = int(payload["max_len"])
    max_steps = int(payload["max_steps"])
    patch_side = int(payload["patch_side"])
    radius = patch_side // 2
    grid = np.asarray(episode["static_map"], dtype=np.uint8)
    agent_count = len(episode["agents"])
    positions = np.stack([
        np.asarray(agent["positions"], dtype=np.int16)[: max_steps + 1]
        for agent in episode["agents"]
    ])
    targets = np.stack([
        np.asarray(agent["targets"], dtype=np.int16)[: max_steps + 1]
        for agent in episode["agents"]
    ])
    steps = len(episode["agents"][0]["actions"])
    frames = np.zeros((agent_count, max_steps, 3, patch_side, patch_side), dtype=np.float32)
    valid_ticks = np.zeros((agent_count, max_steps), dtype=np.bool_)
    actions = np.full((agent_count, max_steps, max_len), -1, dtype=np.int8)
    lengths = np.zeros((agent_count, max_steps), dtype=np.uint8)
    starts = np.zeros((agent_count, max_steps), dtype=np.bool_)
    fields: dict[tuple[int, int], np.ndarray] = {}

    for tick in range(steps):
        positions_t = positions[:, tick]
        targets_t = targets[:, tick]
        relative = positions_t[None, :, :] - positions_t[:, None, :]
        valid = (
            (np.abs(relative[:, :, 0]) <= radius)
            & (np.abs(relative[:, :, 1]) <= radius)
            & ~np.eye(agent_count, dtype=np.bool_)
        )
        dynamic = np.zeros((agent_count, patch_side, patch_side), dtype=np.float32)
        focal_rows, other_rows = np.nonzero(valid)
        if len(focal_rows):
            dynamic[
                focal_rows,
                relative[focal_rows, other_rows, 0] + radius,
                relative[focal_rows, other_rows, 1] + radius,
            ] = 1.0
        for focal in range(agent_count):
            position = tuple(int(v) for v in positions_t[focal])
            target = tuple(int(v) for v in targets_t[focal])
            if target not in fields:
                fields[target] = distance_field(grid, target)
            patch = mark_target_patch(extract_patch(grid, position, radius), position, target, radius)
            frames[focal, tick] = np.stack((
                patch,
                dynamic[focal],
                distance_patch_from_field(fields[target], position, radius),
            )).astype(np.float32)
    valid_ticks[:, :steps] = True
    for focal, focal_labels in labels.items():
        for start, length, expert_actions in focal_labels:
            if start + length > steps:
                raise ValueError(
                    f"segment exceeds episode horizon: {episode['episode_id']} agent={focal}"
                )
            starts[focal, start] = True
            lengths[focal, start] = length
            actions[focal, start, :length] = expert_actions[:length]
    return int(payload["row_start"]), {
        "frames": frames,
        "valid_ticks": valid_ticks,
        "segment_actions": actions,
        "segment_lengths": lengths,
        "segment_starts": starts,
    }


def convert_persistent_policy_split(
    data_dir: Path,
    split: str,
    max_len: int,
    force: bool = False,
    workers: int = 4,
    progress: bool = True,
    chunk_size: int = PERSISTENT_POLICY_CHUNK_SIZE,
) -> Path:
    """Build one chunked, uncompressed NPZ for persistent policy training."""
    data_dir = Path(data_dir)
    episodes_path = data_dir / f"episodes_{split}.jsonl"
    segments_path = data_dir / f"segments_event_{split}.jsonl.npz"
    output_path = data_dir / f"persistent_policy_{split}.npz"
    if not episodes_path.exists() or not segments_path.exists():
        raise FileNotFoundError(f"persistent policy sources missing for split={split}")
    source_mtime = max(episodes_path.stat().st_mtime_ns, segments_path.stat().st_mtime_ns)
    if output_path.exists() and not force:
        try:
            with np.load(output_path, allow_pickle=False) as cached:
                if (
                    int(cached["format_version"]) == PERSISTENT_POLICY_FORMAT_VERSION
                    and int(cached["max_len"]) == int(max_len)
                    and int(cached["source_mtime_ns"]) >= source_mtime
                    and int(cached["chunk_count"]) > 0
                ):
                    return output_path
        except (KeyError, OSError, ValueError):
            pass

    with np.load(segments_path, allow_pickle=False) as segment_cache:
        by_agent: dict[tuple[str, int], list[tuple[int, int, np.ndarray]]] = {}
        for episode, agent, start, length, actions in zip(
            segment_cache["episode_id"].astype(str),
            segment_cache["agent_id"].astype(np.int32),
            segment_cache["t_start"].astype(np.int32),
            segment_cache["length"].astype(np.int32),
            segment_cache["actions"].astype(np.int8),
        ):
            actual_length = min(int(length), int(max_len))
            by_agent.setdefault((str(episode), int(agent)), []).append((
                int(start), actual_length, np.asarray(actions[:actual_length], dtype=np.int8),
            ))
        patch_side = int(segment_cache["patch"].shape[-1])

    episodes: list[dict] = []
    agent_counts: list[int] = []
    max_steps = 0
    with episodes_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            episode = json.loads(line)
            episodes.append(episode)
            agent_counts.append(len(episode["agents"]))
            max_steps = max(max_steps, len(episode["agents"][0]["actions"]))
    if not episodes or max_steps <= 0:
        raise ValueError(f"no persistent policy sequences found in {episodes_path}")
    total_agents = sum(agent_counts)
    offsets = np.cumsum([0, *agent_counts], dtype=np.int64)
    chunk_boundaries = [0]
    current = 0
    for agent_count in agent_counts:
        if current > chunk_boundaries[-1] and current - chunk_boundaries[-1] + agent_count > int(chunk_size):
            chunk_boundaries.append(current)
        current += agent_count
    if chunk_boundaries[-1] != total_agents:
        chunk_boundaries.append(total_agents)
    chunk_offsets = np.asarray(chunk_boundaries, dtype=np.int64)
    episode_ids = np.empty(total_agents, dtype="<U128")
    agent_ids = np.empty(total_agents, dtype=np.int32)

    with tempfile.TemporaryDirectory(prefix=f"persistent_{split}_", dir=data_dir) as temp_name:
        temp_dir = Path(temp_name)
        chunk_paths: list[dict[str, Path]] = []
        for chunk_index in range(len(chunk_offsets) - 1):
            rows = int(chunk_offsets[chunk_index + 1] - chunk_offsets[chunk_index])
            base = {
                "frames": np.lib.format.open_memmap(
                    temp_dir / f"frames_{chunk_index}.npy", mode="w+",
                    dtype=np.float32, shape=(rows, max_steps, 3, patch_side, patch_side),
                ),
                "valid_ticks": np.lib.format.open_memmap(
                    temp_dir / f"valid_ticks_{chunk_index}.npy", mode="w+",
                    dtype=np.bool_, shape=(rows, max_steps),
                ),
                "segment_actions": np.lib.format.open_memmap(
                    temp_dir / f"segment_actions_{chunk_index}.npy", mode="w+",
                    dtype=np.int8, shape=(rows, max_steps, int(max_len)),
                ),
                "segment_lengths": np.lib.format.open_memmap(
                    temp_dir / f"segment_lengths_{chunk_index}.npy", mode="w+",
                    dtype=np.uint8, shape=(rows, max_steps),
                ),
                "segment_starts": np.lib.format.open_memmap(
                    temp_dir / f"segment_starts_{chunk_index}.npy", mode="w+",
                    dtype=np.bool_, shape=(rows, max_steps),
                ),
            }
            base["segment_actions"][:] = -1
            chunk_paths.append({name: Path(array.filename) for name, array in base.items()})
            for array in base.values():
                array.flush()
                array._mmap.close()
                del array

        payloads = []
        for episode_index, episode in enumerate(episodes):
            episode_id = str(episode["episode_id"])
            row_start = int(offsets[episode_index])
            labels = {
                focal: by_agent.get((episode_id, focal), [])
                for focal in range(len(episode["agents"]))
            }
            payloads.append({
                "episode": episode,
                "labels": labels,
                "max_len": int(max_len),
                "max_steps": max_steps,
                "patch_side": patch_side,
                "row_start": row_start,
            })
        workers = max(1, min(int(workers), len(payloads)))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_persistent_episode_arrays, payload) for payload in payloads]
            iterator = as_completed(futures)
            if progress:
                from tqdm.auto import tqdm
                iterator = tqdm(iterator, total=len(futures), desc=f"Persistent policy {split}", unit="episode")
            for future in iterator:
                row_start, arrays = future.result()
                rows = arrays["frames"].shape[0]
                chunk_index = int(np.searchsorted(chunk_offsets, row_start, side="right") - 1)
                chunk_start = int(chunk_offsets[chunk_index])
                local_start = row_start - chunk_start
                if local_start + rows > int(chunk_offsets[chunk_index + 1] - chunk_start):
                    raise RuntimeError("episode crosses persistent policy chunk boundary")
                for name, value in arrays.items():
                    target = np.load(chunk_paths[chunk_index][name], mmap_mode="r+")
                    target[local_start : local_start + rows] = value
                    target.flush()
                    target._mmap.close()
                    del target
                episode = episodes[int(np.searchsorted(offsets, row_start, side="right") - 1)]
                episode_ids[row_start : row_start + rows] = str(episode["episode_id"])
                agent_ids[row_start : row_start + rows] = np.arange(rows, dtype=np.int32)

        archive = {
            "chunk_offsets": chunk_offsets,
            "episode_id": episode_ids,
            "agent_id": agent_ids,
            "max_len": np.asarray(max_len, dtype=np.int32),
            "source_mtime_ns": np.asarray(source_mtime, dtype=np.int64),
            "format_version": np.asarray(PERSISTENT_POLICY_FORMAT_VERSION, dtype=np.int32),
            "chunk_count": np.asarray(len(chunk_paths), dtype=np.int32),
        }
        mapped_arrays = []
        for chunk_index, paths in enumerate(chunk_paths):
            for name, path in paths.items():
                mapped = np.load(path, mmap_mode="r")
                archive[f"{name}_{chunk_index:04d}"] = mapped
                mapped_arrays.append(mapped)
        temporary = output_path.with_name(output_path.name + ".tmp.npz")
        try:
            np.savez(temporary, **archive)
            temporary.replace(output_path)
        finally:
            archive.clear()
            for mapped in mapped_arrays:
                mmap = getattr(mapped, "_mmap", None)
                if mmap is not None:
                    mmap.close()
            if temporary.exists():
                temporary.unlink()
    print(f"converted persistent policy {split}: {total_agents} agent episodes -> {output_path.name}")
    return output_path


def convert_persistent_policy_data_dir(
    data_dir: Path,
    max_len: int,
    force: bool = False,
    workers: int = 4,
    progress: bool = True,
) -> list[Path]:
    return [
        convert_persistent_policy_split(
            data_dir, split, max_len, force=force, workers=workers, progress=progress,
        )
        for split in ("train", "val", "test")
    ]



def _check(jsonl_path: Path, npz_path: Path, samples: int = 5) -> bool:
    """Spot-check that the NPZ faithfully reproduces the JSONL records."""
    with np.load(npz_path, allow_pickle=False) as cached:
        arrays = {name: cached[name] for name in cached.files}
    rng = np.random.default_rng(0)
    total = int(arrays["count"])
    ok = True
    for index in sorted(rng.choice(total, size=min(samples, total), replace=False).tolist()):
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for _ in range(index + 1):
                line = handle.readline()
        record = json.loads(line)
        length = min(int(record.get("length", len(record["actions"]))), int(arrays["max_len"]))
        expected = {
            "length": length,
            "actions": [int(a) for a in record["actions"][:length]],
            "goal_delta": [int(v) for v in record["goal_delta"]],
            "start_pos": [int(v) for v in record["start_pos"]],
            "target": [int(v) for v in record["target"]],
            "episode_id": str(record["episode_id"]),
            "semantic": str(record.get("semantic", "mixed_motion")),
            "geometry": str(record.get("geometry", "corridor")),
            "map_type": str(record.get("map_type", "pogema")),
        }
        actual = {
            "length": int(arrays["length"][index]),
            "actions": [int(a) for a in arrays["actions"][index, :length]],
            "goal_delta": [int(v) for v in arrays["goal_delta"][index]],
            "start_pos": [int(v) for v in arrays["start_pos"][index]],
            "target": [int(v) for v in arrays["target"][index]],
            "episode_id": str(arrays["episode_id"][index]),
            "semantic": str(arrays["semantic_names"][int(arrays["semantic_id"][index])]),
            "geometry": str(arrays["geometry_names"][int(arrays["geometry_id"][index])]),
            "map_type": str(arrays["map_type_names"][int(arrays["map_type_id"][index])]),
        }
        patch_match = np.array_equal(arrays["patch"][index], np.asarray(record["local_static_patch"], dtype=np.float32))
        distance_match = np.array_equal(
            arrays["distance"][index],
            np.asarray(record.get("local_distance", np.zeros_like(np.asarray(record["local_static_patch"], dtype=np.float32))), dtype=np.float32),
        )
        dynamic_match = np.array_equal(arrays["dynamic"][index], np.asarray(record["local_dynamic"], dtype=np.float32))
        for key in expected:
            if expected[key] != actual[key]:
                print(f"  mismatch row {index} field {key}: json={expected[key]!r} npz={actual[key]!r}")
                ok = False
        if not (patch_match and distance_match and dynamic_match):
            print(f"  mismatch row {index} dense arrays: patch={patch_match} distance={distance_match} dynamic={dynamic_match}")
            ok = False
    print(f"check {'OK' if ok else 'FAILED'}: {samples} sample(s) from {npz_path.name}")
    return ok


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert segmented JSONL data to NPZ archives")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data-dir", type=Path, help="convert every segments_*.jsonl in this directory")
    group.add_argument("--input", type=Path, help="single segments JSONL file to convert")
    parser.add_argument("--output", type=Path, default=None, help="explicit NPZ output path (only with --input)")
    parser.add_argument("--max-len", type=int, default=8, help="token max length used to pad action arrays")
    parser.add_argument("--force", action="store_true", help="rebuild even if a fresh archive already exists")
    parser.add_argument("--check", type=int, default=0, metavar="N", help="spot-check N random records after converting")
    args = parser.parse_args(argv)

    if args.data_dir is not None:
        converted = convert_data_dir(args.data_dir, args.max_len, force=args.force)
        if args.check and converted:
            _check(Path(args.data_dir) / converted[0].name.replace(".npz", ""), converted[0], samples=args.check)
        return
    output_path = convert_jsonl_to_npz(args.input, args.max_len, force=args.force)
    if args.output is not None:
        output_path.replace(args.output)
        output_path = args.output
    if args.check:
        _check(args.input, output_path, samples=args.check)


if __name__ == "__main__":
    main()
