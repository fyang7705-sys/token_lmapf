from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .constants import ACTION_TO_DELTA, WAIT, action_from_positions
from .geometry import distance_patch, extract_patch, geometry_label, is_free, route_patch

SEMANTIC_NAMES = (
    "wait",
    "straight_open",
    "wall_follow_straight",
    "corridor_straight",
    "turn",
    "mixed_motion",
)
SEMANTIC_TO_ID = {name: index for index, name in enumerate(SEMANTIC_NAMES)}


@dataclass(frozen=True)
class DataConfig:
    seed: int = 7
    train_episodes: int = 32
    val_episodes: int = 8
    test_episodes: int = 8
    num_agents: int = 6
    episode_steps: int = 64
    max_segment_len: int = 8
    # Ordinary event changes are delayed until this many actions have been
    # accumulated. Task and wait transitions remain hard boundaries.
    event_min_len: int = 3
    patch_radius: int = 5
def _boundary(
    actions: list[int],
    positions: list[tuple[int, int]],
    targets: list[tuple[int, int]],
    grid: np.ndarray,
    start: int,
    t: int,
    max_len: int,
    event_min_len: int,
) -> str | None:
    if t - start >= max_len:
        return "max_len"
    if targets[t] != targets[t - 1]:
        return "target_change"
    if actions[t] != actions[t - 1]:
        if actions[t] == WAIT or actions[t - 1] == WAIT:
            return "wait_transition"
    # Reversals and static-geometry transitions are useful semantic cues, but
    # cutting on each cue creates predominantly one-step tokens.  They are
    # soft boundaries: retain them only after a short macro-action has formed.
    if t - start < max(1, event_min_len):
        return None
    if actions[t] != actions[t - 1]:
        opposite = {int(actions[t]), int(actions[t - 1])} in ({1, 2}, {3, 4})
        if opposite:
            return "reverse_direction"
    before, after = geometry_label(grid, positions[t - 1]), geometry_label(grid, positions[t])
    if before != after:
        return f"geometry:{before}->{after}"
    return None


def segment_episode(episode: dict, cfg: DataConfig) -> list[dict]:
    """Split an expert trajectory into natural Event segments."""
    grid = np.asarray(episode["static_map"], dtype=np.uint8)
    samples: list[dict] = []
    for agent in episode["agents"]:
        positions = [tuple(p) for p in agent["positions"]]
        targets = [tuple(p) for p in agent["targets"]]
        actions = [int(a) for a in agent["actions"]]
        start, reason = 0, "episode_start"
        for t in range(1, len(actions)):
            why = _boundary(actions, positions, targets, grid, start, t, cfg.max_segment_len, cfg.event_min_len)
            if why is None:
                continue
            samples.append(_make_sample(episode, agent["agent_id"], grid, positions, targets, actions, start, t, reason, cfg, "event"))
            start, reason = t, why
        if start < len(actions):
            samples.append(_make_sample(episode, agent["agent_id"], grid, positions, targets, actions, start, len(actions), reason, cfg, "event"))
    return samples


def segment_event_prefixes(episode: dict, cfg: DataConfig) -> list[dict]:
    """Emit 1..L prefixes of the natural Event segments used by policy training."""
    grid = np.asarray(episode["static_map"], dtype=np.uint8)
    agents = {int(agent["agent_id"]): agent for agent in episode["agents"]}
    samples: list[dict] = []
    # Event boundaries are defined exactly once by segment_episode. Prefixes
    # augment those complete events; they must never introduce fresh boundaries.
    for event in segment_episode(episode, cfg):
        agent = agents[int(event["agent_id"])]
        positions = [tuple(point) for point in agent["positions"]]
        targets = [tuple(point) for point in agent["targets"]]
        actions = [int(action) for action in agent["actions"]]
        start = int(event["t_start"])
        source_length = int(event["length"])
        end = start + source_length
        source_id = f"{episode['episode_id']}:{agent['agent_id']}:{start}:{end}"
        source_actions = list(event["actions"])
        for prefix_length in range(1, source_length + 1):
            prefix_actions = source_actions[:prefix_length]
            sample = dict(event)
            sample.update({
                "length": prefix_length,
                "actions": prefix_actions,
                "semantic": segment_semantic(grid, positions[start : start + prefix_length + 1], prefix_actions),
                "segmentation": "event_prefix",
                "source_event_id": source_id,
                "source_event_length": source_length,
                "prefix_length": prefix_length,
                "is_full_event": prefix_length == source_length,
            })
            samples.append(sample)
    return samples


def _make_sample(episode: dict, agent_id: int, grid: np.ndarray, positions: list[tuple[int, int]], targets: list[tuple[int, int]], actions: list[int], start: int, end: int, reason: str, cfg: DataConfig, method: str) -> dict:
    position, target = positions[start], targets[start]
    size = 2 * cfg.patch_radius + 1
    dynamic = np.zeros((2, size, size), dtype=np.float32)
    for other in episode["agents"]:
        if int(other["agent_id"]) == int(agent_id):
            continue
        other_positions = [tuple(p) for p in other["positions"]]
        for offset in range(0, min(cfg.max_segment_len, len(other_positions) - start - 1) + 1):
            other_pos = other_positions[start + offset]
            x = other_pos[0] - position[0] + cfg.patch_radius
            y = other_pos[1] - position[1] + cfg.patch_radius
            if 0 <= x < size and 0 <= y < size:
                if offset == 0:
                    dynamic[0, x, y] = 1.0
                else:
                    dynamic[1, x, y] = max(dynamic[1, x, y], 1.0 / offset)
    return {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "experiment": episode.get("experiment"),
        "num_agents": episode.get("num_agents"),
        "map_type": episode["map_type"],
        "agent_id": agent_id,
        "t_start": start,
        "length": end - start,
        "actions": actions[start:end],
        "start_pos": list(position),
        "target": list(target),
        "goal_delta": [target[0] - position[0], target[1] - position[1]],
        "geometry": geometry_label(grid, position),
        "semantic": segment_semantic(grid, positions[start : end + 1], actions[start:end]),
        "boundary_reason": reason,
        "segmentation": method,
        "local_static_patch": extract_patch(grid, position, cfg.patch_radius).tolist(),
        "local_route": route_patch(grid, position, target, cfg.patch_radius).tolist(),
        "local_distance": distance_patch(grid, position, target, cfg.patch_radius).tolist(),
        "local_dynamic": dynamic.tolist(),
    }


def segment_semantic(grid: np.ndarray, positions: list[tuple[int, int]], actions: list[int]) -> str:
    """Geometry-action label used for diagnostics and code-semantic regularization.

    The tokenizer never receives this handcrafted label as an input. It must
    infer it from the static patch and primitive action segment.
    """
    moving = [int(action) for action in actions if int(action) != WAIT]
    if not moving:
        return "wait"
    if len(set(moving)) > 1:
        opposites = {frozenset((1, 2)), frozenset((3, 4))}
        return "mixed_motion" if any(pair.issubset(set(moving)) for pair in opposites) else "turn"
    action = moving[0]
    dx, dy = ACTION_TO_DELTA[action]
    wall_hits = corridor_hits = samples = 0
    for position, step_action in zip(positions[:-1], actions):
        if int(step_action) == WAIT:
            continue
        samples += 1
        left = (position[0] - dy, position[1] + dx)
        right = (position[0] + dy, position[1] - dx)
        wall_hits += int(not is_free(grid, left) or not is_free(grid, right))
        corridor_hits += int(geometry_label(grid, position) == "corridor")
    if samples and corridor_hits / samples >= 0.5:
        return "corridor_straight"
    if samples and wall_hits / samples >= 0.5:
        return "wall_follow_straight"
    return "straight_open"


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def iter_jsonl(path: Path) -> Iterable[dict]:
    """Yield JSONL records without retaining an entire collection in memory."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
