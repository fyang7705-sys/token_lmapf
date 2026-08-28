from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

XY = Tuple[int, int]


def as_obstacle_array(static_map) -> np.ndarray:
    """Return a uint8 HxW obstacle array: 1 obstacle, 0 free."""
    arr = np.asarray(static_map)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr


def in_bounds(grid: np.ndarray, pos: XY) -> bool:
    x, y = int(pos[0]), int(pos[1])
    return 0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]


def is_free(grid: np.ndarray, pos: XY) -> bool:
    return in_bounds(grid, pos) and int(grid[int(pos[0]), int(pos[1])]) == 0


def free_neighbors(grid: np.ndarray, pos: XY) -> List[XY]:
    x, y = int(pos[0]), int(pos[1])
    out: List[XY] = []
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        np_ = (x + dx, y + dy)
        if is_free(grid, np_):
            out.append(np_)
    return out


def free_degree(grid: np.ndarray, pos: XY) -> int:
    return len(free_neighbors(grid, pos))


def extract_static_patch(static_map, center: XY, radius: int, pad_value: int = 1) -> np.ndarray:
    """Agent-centered obstacle patch with out-of-map padded as obstacles."""
    grid = as_obstacle_array(static_map)
    x, y = int(center[0]), int(center[1])
    size = 2 * int(radius) + 1
    patch = np.full((size, size), pad_value, dtype=np.uint8)
    for i, dx in enumerate(range(-radius, radius + 1)):
        for j, dy in enumerate(range(-radius, radius + 1)):
            xx, yy = x + dx, y + dy
            if 0 <= xx < grid.shape[0] and 0 <= yy < grid.shape[1]:
                patch[i, j] = grid[xx, yy]
    return patch


def canonical_patch_bytes(patch: np.ndarray) -> bytes:
    """Canonical bytes over 4 rotations and horizontal flips for coarse matching/debug."""
    p = np.asarray(patch, dtype=np.uint8)
    variants = []
    for k in range(4):
        r = np.rot90(p, k)
        variants.append(r.tobytes())
        variants.append(np.fliplr(r).tobytes())
    return min(variants)


def is_local_articulation(grid: np.ndarray, pos: XY, radius: int = 2) -> bool:
    """Approximate bottleneck detector: removing pos disconnects free cells in a local window."""
    if not is_free(grid, pos):
        return False
    x0, y0 = int(pos[0]), int(pos[1])
    cells: List[XY] = []
    cell_set = set()
    for x in range(max(0, x0 - radius), min(grid.shape[0], x0 + radius + 1)):
        for y in range(max(0, y0 - radius), min(grid.shape[1], y0 + radius + 1)):
            if (x, y) != (x0, y0) and int(grid[x, y]) == 0:
                cells.append((x, y))
                cell_set.add((x, y))
    if len(cells) <= 1:
        return False
    start = cells[0]
    seen = {start}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nb in free_neighbors(grid, cur):
            if nb in cell_set and nb not in seen:
                seen.add(nb)
                q.append(nb)
    return len(seen) < len(cells)


def geometry_label(static_map, pos: XY) -> str:
    """Rule-based local geometry label used only for segmentation/analysis.

    ConditionalAutoencoder training should still consume the raw static patch, not this label.
    """
    grid = as_obstacle_array(static_map)
    if not is_free(grid, pos):
        return "obstacle"
    deg = free_degree(grid, pos)
    if deg <= 1:
        return "dead_end"
    if deg >= 3:
        return "junction"
    if is_local_articulation(grid, pos):
        return "bottleneck"
    nbs = free_neighbors(grid, pos)
    if len(nbs) == 2:
        # opposite neighbors -> corridor, perpendicular neighbors -> corner
        dx1, dy1 = nbs[0][0] - pos[0], nbs[0][1] - pos[1]
        dx2, dy2 = nbs[1][0] - pos[0], nbs[1][1] - pos[1]
        if dx1 + dx2 == 0 and dy1 + dy2 == 0:
            return "corridor"
        return "corner"
    return "open"


def static_path_valid(static_map, positions: Sequence[XY]) -> bool:
    grid = as_obstacle_array(static_map)
    return all(is_free(grid, p) for p in positions)


def geometry_signature(static_map, pos: XY, patch_radius: int = 5) -> Dict:
    grid = as_obstacle_array(static_map)
    patch = extract_static_patch(grid, pos, patch_radius)
    return {
        "label": geometry_label(grid, pos),
        "degree": free_degree(grid, pos) if is_free(grid, pos) else 0,
        "is_bottleneck": bool(is_local_articulation(grid, pos)),
        "patch_radius": int(patch_radius),
        "patch_obstacle_count": int(patch.sum()),
        "patch_free_count": int(patch.size - int(patch.sum())),
    }
