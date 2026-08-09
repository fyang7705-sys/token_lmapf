from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

XY = Tuple[int, int]

# POGEMA / GridConfig convention used by the benchmark baselines:
# 0 stay, 1 up, 2 down, 3 left, 4 right in (row, col) / (x, y) coordinates.
ACTION_TO_DELTA: Dict[int, XY] = {
    0: (0, 0),
    1: (-1, 0),
    2: (1, 0),
    3: (0, -1),
    4: (0, 1),
}
DELTA_TO_ACTION: Dict[XY, int] = {v: k for k, v in ACTION_TO_DELTA.items()}
ACTION_NAMES: Dict[int, str] = {
    0: "Wait",
    1: "Up",
    2: "Down",
    3: "Left",
    4: "Right",
}


def to_xy(value) -> XY:
    """Convert numpy/list/tuple coordinate to a JSON-stable (int, int)."""
    return int(value[0]), int(value[1])


def action_from_positions(src: XY, dst: XY) -> int:
    dx = int(dst[0]) - int(src[0])
    dy = int(dst[1]) - int(src[1])
    return DELTA_TO_ACTION.get((dx, dy), 0)


def positions_to_actions(positions: Sequence[XY]) -> List[int]:
    return [action_from_positions(positions[i], positions[i + 1]) for i in range(len(positions) - 1)]


def apply_action(pos: XY, action: int) -> XY:
    dx, dy = ACTION_TO_DELTA[int(action)]
    return int(pos[0]) + dx, int(pos[1]) + dy


def segment_displacement(actions: Sequence[int]) -> XY:
    x = y = 0
    for a in actions:
        dx, dy = ACTION_TO_DELTA[int(a)]
        x += dx
        y += dy
    return x, y
