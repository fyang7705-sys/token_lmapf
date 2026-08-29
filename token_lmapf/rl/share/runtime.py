from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from ...core.constants import ACTION_TO_DELTA, WAIT, apply_action
from ...core.coordination import ActiveToken, PlanningTransaction
from ...core.geometry import distance_field
from ...core.reservation import ReservationTable
from ...training.runtime import seed_everything


def configured_collision_handling(config: dict) -> str:
    """Return the single low-level execution mode shared by RL and evaluation."""
    value = config.get("execution", "reservation_pibt")
    if isinstance(value, dict):
        value = value.get("collision_handling", "reservation_pibt")
    value = str(value)
    if value not in {"soft_collision", "reservation_pibt"}:
        raise ValueError(
            "execution must be 'soft_collision' or 'reservation_pibt'"
        )
    return value

def _configure_rollout_worker(seed: int) -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    seed_everything(seed)


def _decoder_rl_agent_frames_vectorized(
    grid: np.ndarray,
    positions: list[tuple[int, int]],
    goals: list[tuple[int, int]],
    radius: int,
    distance_fields: dict[tuple[int, int], np.ndarray],
) -> np.ndarray:
    """Build every agent's three-channel local frame in one NumPy pass.

    This exactly preserves :func:`_agent_frame`'s boundary padding and target
    marker semantics, while replacing its agent-by-agent dynamic occupancy
    loop with a broadcasted relative-position scatter.
    """
    positions_array = np.asarray(positions, dtype=np.int64)
    goals_array = np.asarray(goals, dtype=np.int64)
    count = int(positions_array.shape[0])
    side = 2 * int(radius) + 1
    offsets = np.arange(-int(radius), int(radius) + 1, dtype=np.int64)
    offset_x, offset_y = np.meshgrid(offsets, offsets, indexing="ij")
    row = positions_array[:, 0, None, None] + offset_x
    col = positions_array[:, 1, None, None] + offset_y

    padded_grid = np.pad(grid, int(radius), mode="constant", constant_values=1)
    static = padded_grid[row + int(radius), col + int(radius)].astype(np.float32)
    target_relative = goals_array - positions_array + int(radius)
    target_visible = (
        (target_relative[:, 0] >= 0) & (target_relative[:, 0] < side)
        & (target_relative[:, 1] >= 0) & (target_relative[:, 1] < side)
    )
    visible_rows = np.nonzero(target_visible)[0]
    static[visible_rows, target_relative[visible_rows, 0], target_relative[visible_rows, 1]] = -1.0

    dynamic = np.zeros((count, side, side), dtype=np.float32)
    relative_positions = positions_array[None, :, :] - positions_array[:, None, :] + int(radius)
    owner, other = np.indices((count, count))
    in_patch = (
        (owner != other)
        & (relative_positions[..., 0] >= 0) & (relative_positions[..., 0] < side)
        & (relative_positions[..., 1] >= 0) & (relative_positions[..., 1] < side)
    )
    owner = owner[in_patch]
    dynamic[owner, relative_positions[in_patch, 0], relative_positions[in_patch, 1]] = 1.0

    fields = np.stack([
        _cached_distance_field(distance_fields, grid, tuple(goal))
        for goal in goals_array
    ])
    distance_limit = np.iinfo(np.int32).max
    padded_fields = np.pad(
        fields, ((0, 0), (int(radius), int(radius)), (int(radius), int(radius))),
        mode="constant", constant_values=distance_limit,
    )
    agents = np.arange(count)[:, None, None]
    local_distance = padded_fields[agents, row + int(radius), col + int(radius)]
    current_distance = fields[np.arange(count), positions_array[:, 0], positions_array[:, 1]]
    guidance = np.ones((count, side, side), dtype=np.float32)
    reachable = (current_distance[:, None, None] < distance_limit) & (local_distance < distance_limit)
    guidance[reachable] = (
        np.clip(
            local_distance[reachable].astype(np.int64)
            - np.broadcast_to(current_distance[:, None, None], local_distance.shape)[reachable],
            -20,
            20,
        ).astype(np.float32) / 20.0
    )
    return np.stack((static, dynamic, guidance), axis=1).astype(np.float32, copy=False)


def _decoder_rl_reservation_pibt_actions(
    grid: np.ndarray,
    distance_fields: dict[tuple[int, int], np.ndarray],
    positions: list[tuple[int, int]],
    goals: list[tuple[int, int]],
    proposed_actions: list[int],
    task_start_ticks: list[int],
    tick: int,
) -> tuple[list[int], set[int]]:
    """Project one joint decoder action through reservation + local PIBT."""
    count = len(positions)
    if not (len(goals) == len(proposed_actions) == len(task_start_ticks) == count):
        raise ValueError("decoder RL reservation/PIBT inputs must have equal agent counts")
    table = ReservationTable()
    active: list[ActiveToken | None] = [None] * count
    fallback: set[int] = set()

    def priority(agent: int) -> tuple[int, int]:
        return int(tick) - int(task_start_ticks[agent]), -int(agent)

    order = sorted(range(count), key=priority, reverse=True)

    def make_active(agent: int, action: int, source: str = "pibt") -> ActiveToken | None:
        if action not in ACTION_TO_DELTA:
            return None
        start = positions[agent]
        destination = apply_action(start, int(action))
        legal = (
            0 <= destination[0] < grid.shape[0]
            and 0 <= destination[1] < grid.shape[1]
            and int(grid[destination]) == 0
        )
        if not legal:
            return None
        return ActiveToken(
            code=None, actions=(int(action),), path=(start, destination),
            source="wait" if int(action) == WAIT else source, progress=0.0,
        )

    # Preserve every conflict-free decoder proposal first. Rejected roots and
    # any agents they block are the only agents reassigned by local PIBT.
    for agent in order:
        token = make_active(agent, int(proposed_actions[agent]), "policy")
        if token is None or table.replace_plan(agent, int(tick), list(token.path)):
            fallback.add(agent)
            continue
        active[agent] = token

    transaction = PlanningTransaction(table)

    def candidate_actions(agent: int, preferred: tuple[int, ...] = ()) -> list[int]:
        ordered = list(dict.fromkeys(
            int(action) for action in preferred
            if int(action) in ACTION_TO_DELTA and int(action) != WAIT
        ))
        moves = [
            int(action) for action in ACTION_TO_DELTA
            if int(action) != WAIT and int(action) not in ordered
        ]
        field = _cached_distance_field(distance_fields, grid, goals[agent])
        start = positions[agent]

        def progress(action: int) -> float:
            destination = apply_action(start, action)
            if not (
                0 <= destination[0] < grid.shape[0]
                and 0 <= destination[1] < grid.shape[1]
                and int(grid[destination]) == 0
            ):
                return float("-inf")
            return float(field[start]) - float(field[destination])

        moves.sort(key=lambda action: (-progress(action), action))
        return ordered + moves + [WAIT]

    def run_pibt(root: int) -> bool:
        marker = transaction.marker()
        root_priority = priority(root)
        participants: set[int] = set()
        assigned: set[int] = set()
        visiting: set[int] = set()

        def restore(choice_marker: int, old_participants: set[int], old_assigned: set[int]) -> None:
            transaction.rollback(choice_marker)
            participants.clear()
            participants.update(old_participants)
            assigned.clear()
            assigned.update(old_assigned)

        def assign(agent: int, preferred: tuple[int, ...] = ()) -> bool:
            if agent in assigned:
                return True
            if agent in visiting:
                return False
            visiting.add(agent)
            if agent not in participants:
                participants.add(agent)
                transaction.stage_unplanned(agent, int(tick), "pibt")
            for action in candidate_actions(agent, preferred):
                choice_marker = transaction.marker()
                old_participants, old_assigned = set(participants), set(assigned)
                token = make_active(agent, action)
                if token is None:
                    continue
                conflicts = transaction.table.conflicts(agent, int(tick), list(token.path))
                owners = {conflict.other_agent for conflict in conflicts}
                if any(owner in visiting or priority(owner) >= root_priority for owner in owners):
                    continue
                if all(assign(owner) for owner in sorted(owners, key=priority, reverse=True)):
                    conflicts = transaction.table.conflicts(agent, int(tick), list(token.path))
                    if not conflicts and transaction.stage_plan(
                        agent, int(tick), token, "pibt",
                    ):
                        assigned.add(agent)
                        visiting.remove(agent)
                        return True
                restore(choice_marker, old_participants, old_assigned)
            visiting.remove(agent)
            return False

        if assign(root, (int(proposed_actions[root]),)):
            return True
        transaction.rollback(marker)
        return False

    def stage_component_wait(root: int) -> bool:
        marker = transaction.marker()
        component: set[int] = set()
        pending = [root]
        while pending:
            agent = pending.pop()
            if agent in component:
                continue
            conflicts = transaction.table.hold_conflicts(agent, int(tick), positions[agent])
            component.add(agent)
            transaction.stage_unplanned(agent, int(tick), "component_wait")
            pending.extend(
                conflict.other_agent for conflict in conflicts
                if conflict.other_agent not in component
            )
        for agent in sorted(component):
            token = make_active(agent, WAIT)
            if token is None or not transaction.stage_plan(
                agent, int(tick), token, "component_wait",
            ):
                transaction.rollback(marker)
                return False
        return True

    for agent in (candidate for candidate in order if candidate in fallback):
        if transaction.plans.get(agent) is not None:
            continue
        if not run_pibt(agent) and not stage_component_wait(agent):
            raise RuntimeError("decoder RL PIBT fallback has no collision-free WAIT transaction")

    for agent, token in transaction.plans.items():
        active[agent] = token
    transaction.commit()
    applied = [
        WAIT if token is None or token.next_action is None else int(token.next_action)
        for token in active
    ]
    interventions = {
        agent for agent, (proposed, executed) in enumerate(zip(proposed_actions, applied))
        if int(proposed) != int(executed)
    }
    return applied, interventions


def _rollout_map_key(job: tuple, radius: int) -> str:
    _, maps, _, scenario, _ = job
    map_text = maps[scenario["map_name"]]
    payload = f"radius={int(radius)}\n{map_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def preprocess_rollout_distance_fields(
    jobs: list[tuple], cache_root: Path, radius: int,
) -> dict[str, Path]:
    """Materialize one memory-mapped distance-field table per static map."""
    from pogema import GridConfig

    grouped: dict[str, dict] = {}
    for job in jobs:
        _, maps, _, scenario, num_agents = job
        key = _rollout_map_key(job, radius)
        entry = grouped.setdefault(key, {
            "map_text": maps[scenario["map_name"]], "targets": set(),
        })
        entry["targets"].update(
            tuple(int(value) for value in target)
            for stream in scenario["targets_xy"][: int(num_agents)]
            for target in stream
        )

    cache_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, entry in grouped.items():
        directory = cache_root / key
        directory.mkdir(parents=True, exist_ok=True)
        parsed = GridConfig.str_map_to_list(
            entry["map_text"], free=0, obstacle=1,
        )
        entry["targets"].update(
            tuple(int(value) for value in target)
            for target_pool in parsed[3:5]
            for target in (target_pool or ())
        )
        shifted_targets = {
            (target[0] + int(radius), target[1] + int(radius))
            for target in entry["targets"]
        }
        targets = np.asarray(sorted(shifted_targets), dtype=np.int32)
        targets_path = directory / "targets.npy"
        fields_path = directory / "fields.npy"
        cached_targets = np.load(targets_path) if targets_path.exists() else None
        if (
            cached_targets is None
            or not np.array_equal(cached_targets, targets)
            or not fields_path.exists()
        ):
            grid = np.pad(
                np.asarray(parsed[0], dtype=np.uint8), int(radius),
                constant_values=1,
            )
            fields = np.stack([
                distance_field(grid, tuple(int(value) for value in target))
                for target in targets
            ])
            np.save(targets_path, targets)
            np.save(fields_path, fields)
        paths[key] = directory
    return paths


def load_rollout_distance_fields(directory: Path) -> dict[tuple[int, int], np.ndarray]:
    targets = np.load(directory / "targets.npy", mmap_mode="r")
    fields = np.load(directory / "fields.npy", mmap_mode="r")
    return {
        tuple(int(value) for value in target): fields[index]
        for index, target in enumerate(targets)
    }


def _cached_distance_field(
    fields: dict[tuple[int, int], np.ndarray],
    grid: np.ndarray,
    target: tuple[int, int],
) -> np.ndarray:
    del grid
    return fields[target]


def _sample_distinct_scenario_jobs(
    candidates: list[tuple],
    job_count: int,
    seed: int,
) -> list[tuple]:
    """Randomly pair distinct scenarios with configured agent-count variants."""
    grouped: dict[tuple[str, int], list[tuple]] = {}
    for job in candidates:
        experiment, _, scenario_index, _, _ = job
        grouped.setdefault((str(experiment), int(scenario_index)), []).append(job)
    scenario_jobs = list(grouped.values())
    job_count = int(job_count)
    if job_count <= 0:
        raise ValueError("rollout job count must be positive")
    if job_count > len(scenario_jobs):
        raise ValueError(
            "requested more distinct rollout scenarios than the training split provides: "
            f"{job_count} > {len(scenario_jobs)}"
        )
    rng = np.random.default_rng(int(seed))
    scenario_indices = rng.choice(
        len(scenario_jobs), size=job_count, replace=False,
    )
    selected = []
    for scenario_index in scenario_indices.tolist():
        variants = scenario_jobs[scenario_index]
        # Agent density is sampled independently after selecting scenarios.
        # Both choices depend only on the epoch seed, never worker scheduling.
        variant_index = int(rng.integers(len(variants)))
        selected.append(variants[variant_index])
    return selected
