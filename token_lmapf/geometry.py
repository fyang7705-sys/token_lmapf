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
    # ``grid`` is usually a uint8 obstacle map, but route and distance fields
    # are float32.  Forcing every patch to uint8 silently destroys distance
    # deltas (and turns negative values into 255), so preserve the input dtype.
    out = np.full((size, size), pad, dtype=grid.dtype)
    x0, y0 = center
    x1, x2 = max(0, x0 - radius), min(grid.shape[0], x0 + radius + 1)
    y1, y2 = max(0, y0 - radius), min(grid.shape[1], y0 + radius + 1)
    ox, oy = x1 - (x0 - radius), y1 - (y0 - radius)
    out[ox : ox + x2 - x1, oy : oy + y2 - y1] = grid[x1:x2, y1:y2]
    return out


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


def shortest_path(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    if start == goal:
        return [start]
    queue = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while queue:
        cur = queue.popleft()
        for nxt in neighbors(grid, cur):
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt == goal:
                path = [nxt]
                while path[-1] != start:
                    path.append(parent[path[-1]])  # type: ignore[arg-type]
                return list(reversed(path))
            queue.append(nxt)
    return [start]


def route_patch(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int], radius: int) -> np.ndarray:
    """Follower-style global shortest-path guidance projected into a local patch."""
    route = np.zeros_like(grid, dtype=np.float32)
    for point in shortest_path(grid, start, goal):
        route[point] = 1.0
    return extract_patch(route, start, radius, pad=0).astype(np.float32)


def distance_patch(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int], radius: int, clip: int = 20) -> np.ndarray:
    """MAPF-GPT-style local cost-to-go deltas, normalized around the ego agent."""
    return distance_patch_from_field(distance_field(grid, goal), start, radius, clip)


def distance_patch_from_field(field: np.ndarray, start: tuple[int, int], radius: int, clip: int = 20) -> np.ndarray:
    """Project a precomputed global distance field into MAPF-GPT-style local deltas."""
    current = int(field[start])
    guidance = np.ones(field.shape, dtype=np.float32)
    reachable = field < np.iinfo(np.int32).max
    if reachable[start]:
        delta = np.clip(field.astype(np.int64) - current, -clip, clip).astype(np.float32) / float(clip)
        guidance[reachable] = delta[reachable]
    return extract_patch(guidance, start, radius, pad=1).astype(np.float32)


def route_patch_from_field(grid: np.ndarray, field: np.ndarray, start: tuple[int, int], radius: int) -> np.ndarray:
    """Recover a deterministic shortest-path trace from a cached distance field."""
    route = np.zeros_like(grid, dtype=np.float32)
    current = start
    max_distance = int(field[start])
    if max_distance >= np.iinfo(np.int32).max:
        return extract_patch(route, start, radius, pad=0).astype(np.float32)
    for _ in range(max_distance + 1):
        route[current] = 1.0
        current_distance = int(field[current])
        if current_distance == 0:
            break
        candidates = [point for point in neighbors(grid, current) if int(field[point]) < current_distance]
        if not candidates:
            break
        current = min(candidates, key=lambda point: (int(field[point]), point))
    return extract_patch(route, start, radius, pad=0).astype(np.float32)


def distance_field(grid: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
    """Shortest-path distance to a fixed goal for O(1) macro progress checks."""
    distances = np.full(grid.shape, np.iinfo(np.int32).max, dtype=np.int32)
    if not is_free(grid, goal):
        return distances
    distances[goal] = 0
    queue = deque([goal])
    while queue:
        current = queue.popleft()
        for nxt in neighbors(grid, current):
            if distances[nxt] != np.iinfo(np.int32).max:
                continue
            distances[nxt] = distances[current] + 1
            queue.append(nxt)
    return distances
