from __future__ import annotations

from typing import Final

WAIT: Final = 0
UP: Final = 1
DOWN: Final = 2
LEFT: Final = 3
RIGHT: Final = 4
EOS: Final = 5
BOS: Final = 6

ACTION_TO_DELTA: Final = {
    WAIT: (0, 0),
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}
DELTA_TO_ACTION: Final = {delta: action for action, delta in ACTION_TO_DELTA.items()}
ACTION_NAMES: Final = ["Wait", "Up", "Down", "Left", "Right"]
NUM_ACTIONS: Final = 5
DECODER_VOCAB: Final = 6


def apply_action(position: tuple[int, int], action: int) -> tuple[int, int]:
    dx, dy = ACTION_TO_DELTA[int(action)]
    return position[0] + dx, position[1] + dy


def action_from_positions(src: tuple[int, int], dst: tuple[int, int]) -> int:
    return DELTA_TO_ACTION.get((dst[0] - src[0], dst[1] - src[1]), WAIT)

