from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .action_utils import ACTION_NAMES, apply_action, segment_displacement
    from .geometry import extract_static_patch, geometry_label, geometry_signature, static_path_valid
except ImportError:  # pragma: no cover - allows running as a script from this folder
    from action_utils import ACTION_NAMES, apply_action, segment_displacement
    from geometry import extract_static_patch, geometry_label, geometry_signature, static_path_valid

XY = Tuple[int, int]


@dataclass
class SegmentConfig:
    max_len: int = 8
    patch_radius: int = 5
    min_wait_run: int = 2
    split_on_direction_change: bool = True
    split_on_geometry_change: bool = True
    split_on_target_change: bool = True
    split_wait_runs: bool = True


def _target_at(targets: Optional[Sequence[XY]], t: int) -> Optional[XY]:
    if targets is None or len(targets) == 0:
        return None
    if t < len(targets):
        return targets[t]
    return targets[-1]


def _positions_for_segment(start_pos: XY, actions: Sequence[int]) -> List[XY]:
    positions = [tuple(map(int, start_pos))]
    cur = positions[0]
    for action in actions:
        cur = apply_action(cur, int(action))
        positions.append(cur)
    return positions


def should_split_before(
    actions: Sequence[int],
    positions: Sequence[XY],
    static_map,
    start_t: int,
    t: int,
    cfg: SegmentConfig,
    targets: Optional[Sequence[XY]] = None,
) -> Optional[str]:
    """Return split reason if a new segment should start at action index t.

    Here t is the index of the next action, and current segment covers
    [start_t, t).  We never split at start_t.
    """
    if t <= start_t:
        return None
    cur_len = t - start_t
    if cur_len >= cfg.max_len:
        return "max_len"

    prev_a = int(actions[t - 1])
    cur_a = int(actions[t]) if t < len(actions) else prev_a

    if cfg.split_on_target_change:
        prev_target = _target_at(targets, t - 1)
        cur_target = _target_at(targets, t)
        if prev_target is not None and cur_target is not None and tuple(prev_target) != tuple(cur_target):
            return "target_change"

    if cfg.split_wait_runs:
        # Boundary before entering a meaningful wait run.
        if cur_a == 0 and prev_a != 0:
            run = 0
            k = t
            while k < len(actions) and int(actions[k]) == 0:
                run += 1
                k += 1
            if run >= cfg.min_wait_run:
                return "enter_wait_run"
        # Boundary after leaving a wait run.
        if prev_a == 0 and cur_a != 0:
            run = 0
            k = t - 1
            while k >= start_t and int(actions[k]) == 0:
                run += 1
                k -= 1
            if run >= cfg.min_wait_run:
                return "exit_wait_run"

    if cfg.split_on_direction_change:
        # Wait transitions are handled above; single waits may remain inside avoidance segments.
        if prev_a != 0 and cur_a != 0 and prev_a != cur_a:
            return "direction_change"

    if cfg.split_on_geometry_change:
        prev_label = geometry_label(static_map, positions[t - 1])
        cur_label = geometry_label(static_map, positions[t])
        if prev_label != cur_label and {prev_label, cur_label} & {"corridor", "corner", "junction", "bottleneck", "dead_end"}:
            return f"geometry_change:{prev_label}->{cur_label}"

    return None


def split_agent_trajectory(
    *,
    static_map,
    positions: Sequence[XY],
    actions: Sequence[int],
    targets: Optional[Sequence[XY]] = None,
    cfg: SegmentConfig = SegmentConfig(),
    include_patches: bool = True,
) -> List[Dict]:
    """Split one agent trajectory into ConditionalAutoencoder-ready variable-length action segments.

    Each output sample contains the conditioning static patch at the segment start
    and the target action segment.  Dynamic agents/reservations are deliberately
    excluded from tokenizer inputs.
    """
    if len(positions) != len(actions) + 1:
        raise ValueError(f"positions length must equal actions length + 1, got {len(positions)} and {len(actions)}")

    segments: List[Dict] = []
    start = 0
    boundary_reason = "episode_start"

    for t in range(1, len(actions)):
        reason = should_split_before(actions, positions, static_map, start, t, cfg, targets)
        if reason is None:
            continue
        segments.append(_make_segment(static_map, positions, actions, targets, start, t, boundary_reason, cfg, include_patches))
        start = t
        boundary_reason = reason

    if start < len(actions):
        segments.append(_make_segment(static_map, positions, actions, targets, start, len(actions), boundary_reason, cfg, include_patches))
    return segments


def _make_segment(
    static_map,
    positions: Sequence[XY],
    actions: Sequence[int],
    targets: Optional[Sequence[XY]],
    start: int,
    end: int,
    boundary_reason: str,
    cfg: SegmentConfig,
    include_patches: bool,
) -> Dict:
    seg_actions = [int(a) for a in actions[start:end]]
    start_pos = tuple(map(int, positions[start]))
    end_pos = tuple(map(int, positions[end]))
    future_positions = [tuple(map(int, p)) for p in positions[start : end + 1]]
    target = _target_at(targets, start)
    patch = extract_static_patch(static_map, start_pos, cfg.patch_radius) if include_patches else None
    segment = {
        "t_start": int(start),
        "t_end": int(end),
        "length": int(end - start),
        "actions": seg_actions,
        "action_names": [ACTION_NAMES.get(a, str(a)) for a in seg_actions],
        "start_pos": list(start_pos),
        "end_pos": list(end_pos),
        "displacement": list(segment_displacement(seg_actions)),
        "future_positions": [list(p) for p in future_positions],
        "target_xy": list(map(int, target)) if target is not None else None,
        "boundary_reason": boundary_reason,
        "start_geometry": geometry_signature(static_map, start_pos, cfg.patch_radius),
        "end_geometry_label": geometry_label(static_map, end_pos),
        "static_valid": bool(static_path_valid(static_map, future_positions)),
    }
    if include_patches:
        segment["local_static_patch"] = patch.astype(np.uint8).tolist()
    return segment


def split_episode(episode: Dict, cfg: SegmentConfig = SegmentConfig(), include_patches: bool = True) -> Dict:
    static_map = np.asarray(episode["static_map"], dtype=np.uint8)
    out = dict(episode)
    out_agents = []
    for agent in episode["agents"]:
        positions = [tuple(p) for p in agent["positions"]]
        actions = [int(a) for a in agent.get("actions") or []]
        targets = [tuple(t) for t in agent.get("targets", [])] if agent.get("targets") is not None else None
        segments = split_agent_trajectory(
            static_map=static_map,
            positions=positions,
            actions=actions,
            targets=targets,
            cfg=cfg,
            include_patches=include_patches,
        )
        new_agent = dict(agent)
        new_agent["segments"] = segments
        out_agents.append(new_agent)
    out["agents"] = out_agents
    out["segment_config"] = cfg.__dict__.copy()
    return out
