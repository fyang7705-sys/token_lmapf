from __future__ import annotations

from collections import deque

import numpy as np


def in_bounds(grid: np.ndarray, pos: tuple[int, int]) -> bool:
    return 0 <= pos[0] < grid.shape[0] and 0 <= pos[1] < grid.shape[1]


def is_free(grid: np.ndarray, pos: tuple[int, int]) -> bool:
    return in_bounds(grid, pos) and int(grid[pos]) == 0


def neighbors(grid: np.ndarray, pos: tuple[int, int]) -> list[tuple[int, int]]:
    x, y = pos
    return [p for p in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)) if is_free(grid, p)]


def extract_patch(grid: np.ndarray, center: tuple[int, int], radius: int, pad: int = 1) -> np.ndarray:
    size = 2 * radius + 1
    # ``grid`` is usually a uint8 obstacle map, but distance fields are
    # float32. Preserve the input dtype so cost-to-go deltas are not lost.
    out = np.full((size, size), pad, dtype=grid.dtype)
    x0, y0 = center
    x1, x2 = max(0, x0 - radius), min(grid.shape[0], x0 + radius + 1)
    y1, y2 = max(0, y0 - radius), min(grid.shape[1], y0 + radius + 1)
    ox, oy = x1 - (x0 - radius), y1 - (y0 - radius)
    out[ox : ox + x2 - x1, oy : oy + y2 - y1] = grid[x1:x2, y1:y2]
    return out


def mark_target_patch(
    patch: np.ndarray,
    center: tuple[int, int],
    target: tuple[int, int],
    radius: int,
    value: float = -1.0,
) -> np.ndarray:
    """Return a static-obstacle patch with an in-view target marked.

    The original obstacle grid is deliberately left unchanged: it is still
    used for collision checks and distance-field computation.  Only the
    model-facing local patch receives the target sentinel value.  Targets
    outside the patch are ignored.
    """
    # Obstacle maps commonly arrive as uint8; promote before writing -1 so
    # the target sentinel cannot wrap to 255.
    marked = np.asarray(patch, dtype=np.float32).copy()
    x = int(target[0]) - int(center[0]) + int(radius)
    y = int(target[1]) - int(center[1]) + int(radius)
    if 0 <= x < marked.shape[0] and 0 <= y < marked.shape[1]:
        marked[x, y] = value
    return marked


def geometry_label(grid: np.ndarray, pos: tuple[int, int]) -> str:
    nbs = neighbors(grid, pos)
    degree = len(nbs)
    if degree <= 1:
        return "dead_end"
    if degree >= 3:
        return "junction"
    a = (nbs[0][0] - pos[0], nbs[0][1] - pos[1])
    b = (nbs[1][0] - pos[0], nbs[1][1] - pos[1])
    return "corridor" if a[0] + b[0] == 0 and a[1] + b[1] == 0 else "corner"


def connected(grid: np.ndarray) -> bool:
    free = np.argwhere(grid == 0)
    if len(free) == 0:
        return False
    start = tuple(int(v) for v in free[0])
    seen = {start}
    queue = deque([start])
    while queue:
        for nxt in neighbors(grid, queue.popleft()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen) == len(free)


def distance_patch(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int], radius: int, clip: int = 20) -> np.ndarray:
    """MAPF-GPT-style local cost-to-go deltas, normalized around the ego agent."""
    return distance_patch_from_field(distance_field(grid, goal), start, radius, clip)


def distance_patch_from_field(field: np.ndarray, start: tuple[int, int], radius: int, clip: int = 20) -> np.ndarray:
    """Project a precomputed global distance field into MAPF-GPT-style local deltas."""
    current = int(field[start])
    limit = int(np.iinfo(np.int32).max)
    # Only an 11x11 patch is consumed by the policy. Constructing a full-map
    # float guidance array for every decision dominated online allocation time.
    local = extract_patch(field, start, radius, pad=limit)
    guidance = np.ones(local.shape, dtype=np.float32)
    if current < limit:
        reachable = local < limit
        guidance[reachable] = np.clip(local[reachable].astype(np.int64) - current, -clip, clip).astype(np.float32) / float(clip)
    return guidance


def distance_field(grid: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
    """Shortest-path distance to a fixed goal for O(1) macro progress checks."""
    limit = int(np.iinfo(np.int32).max)
    distances = np.full(grid.shape, limit, dtype=np.int32)
    if not is_free(grid, goal):
        return distances
    distances[goal] = 0
    queue = deque([goal])
    while queue:
        current = queue.popleft()
        for nxt in neighbors(grid, current):
            if int(distances[nxt]) != limit:
                continue
            distances[nxt] = distances[current] + 1
            queue.append(nxt)
    return distances
