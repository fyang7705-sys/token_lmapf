"""Hierarchical multi-agent GRPO with reservation/PIBT execution semantics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import json
import random
import time

import numpy as np
import torch
from torch import nn

from .constants import ACTION_TO_DELTA, WAIT, apply_action
from .geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch
from .dynamic_models import DynamicDualVQVAE, RecurrentDualTokenPolicy, load_dynamic_policy
from .reservation import ReservationTable


@dataclass
class RolloutStats:
    completions: int = 0
    progress: float = 0.0
    safety_interventions: int = 0
    stalls: int = 0
    completed_agents: tuple[int, ...] = ()
    per_agent_completion: np.ndarray | None = None
    per_agent_progress: np.ndarray | None = None
    per_agent_safety_intervention: np.ndarray | None = None
    per_agent_stall: np.ndarray | None = None


class CounterfactualWorld:
    """Cloneable lifelong world updated only with pre-projected safe actions."""

    def __init__(
        self,
        grid: np.ndarray,
        starts: list[tuple[int, int]],
        target_streams: list[list[tuple[int, int]]],
        *,
        distance_fields: dict[tuple[int, int], np.ndarray] | None = None,
    ):
        self.grid = np.asarray(grid, dtype=np.uint8)
        self.positions = list(starts)
        self.target_streams = [list(stream) for stream in target_streams]
        self.target_indices = [0] * len(starts)
        self.goals = [stream[0] for stream in self.target_streams]
        self.exhausted = [False] * len(starts)
        self.distance_fields = distance_fields if distance_fields is not None else {
            target: distance_field(self.grid, target)
            for stream in self.target_streams for target in stream
        }
        self.stall_ticks = [0] * len(starts)
        self.goal_ages = [0] * len(starts)

    def clone(self) -> "CounterfactualWorld":
        other = object.__new__(CounterfactualWorld)
        other.grid = self.grid
        other.positions = list(self.positions)
        other.target_streams = self.target_streams
        other.target_indices = list(self.target_indices)
        other.goals = list(self.goals)
        other.exhausted = list(self.exhausted)
        other.distance_fields = self.distance_fields
        other.stall_ticks = list(self.stall_ticks)
        other.goal_ages = list(self.goal_ages)
        return other

    def _distance(self, agent: int, position: tuple[int, int]) -> int:
        return int(self.distance_fields[self.goals[agent]][position])

    def step(
        self,
        actions: list[int],
        stall_threshold: int,
        interventions: set[int] | None = None,
    ) -> tuple[list[int], RolloutStats]:
        """Apply actions already made collision-free by reservation/PIBT."""
        interventions = interventions or set()
        starts = list(self.positions)
        destinations = [apply_action(position, action) for position, action in zip(starts, actions)]
        if len(set(destinations)) != len(destinations):
            raise RuntimeError("reservation/PIBT produced a vertex conflict")
        edges = {(src, dst) for src, dst in zip(starts, destinations) if src != dst}
        if any((dst, src) in edges for src, dst in edges):
            raise RuntimeError("reservation/PIBT produced an edge swap")
        for destination in destinations:
            if not (0 <= destination[0] < self.grid.shape[0] and 0 <= destination[1] < self.grid.shape[1]):
                raise RuntimeError("reservation/PIBT produced an out-of-bounds action")
            if self.grid[destination] != 0:
                raise RuntimeError("reservation/PIBT produced a static collision")
        intervention_flags = np.asarray(
            [float(agent in interventions) for agent in range(len(starts))], dtype=np.float32
        )
        stats = RolloutStats(
            safety_interventions=int(intervention_flags.sum()),
            per_agent_completion=np.zeros(len(starts), dtype=np.float32),
            per_agent_progress=np.zeros(len(starts), dtype=np.float32),
            per_agent_safety_intervention=intervention_flags,
            per_agent_stall=np.zeros(len(starts), dtype=np.float32),
        )
        before = [self._distance(agent, position) for agent, position in enumerate(starts)]
        self.positions = destinations
        completed = []
        for agent, position in enumerate(self.positions):
            after = self._distance(agent, position)
            limit = np.iinfo(np.int32).max
            if before[agent] < limit and after < limit:
                agent_progress = float(before[agent] - after)
                stats.progress += agent_progress
                stats.per_agent_progress[agent] = agent_progress
            if position == self.goals[agent] and not self.exhausted[agent]:
                stats.completions += 1
                stats.per_agent_completion[agent] = 1.0
                completed.append(agent)
                if self.target_indices[agent] + 1 < len(self.target_streams[agent]):
                    self.target_indices[agent] += 1
                    self.goals[agent] = self.target_streams[agent][self.target_indices[agent]]
                else:
                    self.exhausted[agent] = True
                self.goal_ages[agent] = 0
            else:
                self.goal_ages[agent] += 1
            if actions[agent] == WAIT:
                self.stall_ticks[agent] += 1
            else:
                self.stall_ticks[agent] = 0
            stats.stalls += int(self.stall_ticks[agent] >= stall_threshold)
            stats.per_agent_stall[agent] = float(self.stall_ticks[agent] >= stall_threshold)
        stats.completed_agents = tuple(completed)
        return actions, stats


@dataclass
class ExecutorSnapshot:
    world: CounterfactualWorld
    active_actions: list[tuple[int, ...] | None]
    cursors: list[int]
    active_codes: list[int | None]
    active_starts: list[int]
    recurrent_hidden: torch.Tensor | None = None
    clock: int = 0
    interventions_since_boundary: int = 0

    def clone(self) -> "ExecutorSnapshot":
        return ExecutorSnapshot(
            self.world.clone(), list(self.active_actions), list(self.cursors),
            list(self.active_codes), list(self.active_starts),
            None if self.recurrent_hidden is None else self.recurrent_hidden.clone(),
            self.clock, self.interventions_since_boundary,
        )


@dataclass(frozen=True)
class HistoricalFrame:
    tick: int
    positions: tuple[tuple[int, int], ...]
    goals: tuple[tuple[int, int], ...]
    actions: tuple[int, ...]


@dataclass
class TrainingRoot:
    world: CounterfactualWorld
    history: tuple[HistoricalFrame, ...]
    clock: int = 0


def _trailing_count(values: list, end: int, expected) -> int:
    count = 0
    for index in range(end - 1, -1, -1):
        if values[index] != expected:
            break
        count += 1
    return count


def _load_training_roots(
    data_dir: Path, num_agents: int, state_stride: int = 8, burn_in_ticks: int = 16,
    plan_interval: int = 5,
) -> list[TrainingRoot]:
    roots = []
    with (data_dir / "episodes_train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if len(record["agents"]) < num_agents:
                continue
            agents = record["agents"][:num_agents]
            grid = np.asarray(record["static_map"], dtype=np.uint8)
            all_targets = {
                tuple(int(v) for v in target)
                for agent in agents for target in agent["targets"]
            }
            fields = {target: distance_field(grid, target) for target in all_targets}
            episode_steps = min(
                min(len(agent["positions"]), len(agent["targets"]), len(agent["actions"]) + 1)
                for agent in agents
            )
            stride = max(1, int(state_stride))
            interval = max(1, int(plan_interval))
            for time in range(0, episode_steps, stride):
                if time % interval != 0:
                    continue
                streams = []
                for agent in agents:
                    stream = []
                    for target in agent["targets"][time:]:
                        value = tuple(int(v) for v in target)
                        if not stream or value != stream[-1]:
                            stream.append(value)
                    streams.append(stream or [tuple(int(v) for v in agent["targets"][-1])])
                world = CounterfactualWorld(
                    grid,
                    [tuple(int(v) for v in agent["positions"][time]) for agent in agents],
                    streams,
                    distance_fields=fields,
                )
                for index, agent in enumerate(agents):
                    actions = [int(value) for value in agent["actions"]]
                    targets = [tuple(int(v) for v in value) for value in agent["targets"]]
                    world.stall_ticks[index] = _trailing_count(actions, time, WAIT)
                    world.goal_ages[index] = _trailing_count(targets, time, targets[time])
                history = []
                for history_time in range(max(0, time - max(0, int(burn_in_ticks))), time):
                    history.append(HistoricalFrame(
                        history_time,
                        tuple(tuple(int(v) for v in agent["positions"][history_time]) for agent in agents),
                        tuple(tuple(int(v) for v in agent["targets"][history_time]) for agent in agents),
                        tuple(int(agent["actions"][history_time]) for agent in agents),
                    ))
                roots.append(TrainingRoot(world, tuple(history), time))
    if not roots:
        raise ValueError(f"no training episode contains grpo.train_num_agents={num_agents}")
    return roots


def _load_training_worlds(
    data_dir: Path, num_agents: int, state_stride: int = 8,
) -> list[CounterfactualWorld]:
    """Compatibility wrapper for callers that only need the reconstructed world."""
    return [root.world for root in _load_training_roots(data_dir, num_agents, state_stride, 0)]


def _policy_inputs(snapshot: ExecutorSnapshot, agents: list[int], radius: int, device: torch.device):
    patches, dynamics, distances, goals = [], [], [], []
    positions = snapshot.world.positions
    for agent in agents:
        position, goal = positions[agent], snapshot.world.goals[agent]
        patch = mark_target_patch(extract_patch(snapshot.world.grid, position, radius), position, goal, radius)
        dynamic = np.zeros_like(patch, dtype=np.float32)
        for other, other_position in enumerate(positions):
            if other == agent:
                continue
            x, y = other_position[0] - position[0] + radius, other_position[1] - position[1] + radius
            if 0 <= x < dynamic.shape[0] and 0 <= y < dynamic.shape[1]:
                dynamic[x, y] = 1.0
        distance = distance_patch_from_field(snapshot.world.distance_fields[goal], position, radius)
        patches.append(patch); dynamics.append(dynamic); distances.append(distance)
        goals.append(np.clip(np.asarray(goal, dtype=np.float32) - position, -2 * radius - 1, 2 * radius + 1) / (2 * radius + 1))
    def channel(values):
        return torch.from_numpy(np.stack(values)[:, None]).float().to(device)
    output = {
        "patch": channel(patches), "dynamic": channel(dynamics),
        "distance": channel(distances), "goal": torch.from_numpy(np.stack(goals)).float().to(device),
    }
    return output


def _logits(
    policy: RecurrentDualTokenPolicy, batch: dict[str, torch.Tensor], hidden: torch.Tensor | None = None,
) -> torch.Tensor:
    return policy(batch["patch"], batch["goal"], batch["dynamic"], batch["distance"], hidden=hidden)


def _logits_and_summaries(
    policy: RecurrentDualTokenPolicy, batch: dict[str, torch.Tensor], hidden: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits, state, _ = policy(
        batch["patch"], batch["goal"], batch["dynamic"], batch["distance"],
        hidden=hidden, return_state=True,
    )
    return logits, state


def _reset_hidden_on_goal_change(
    hidden: torch.Tensor | None,
    previous_goals: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None,
    current_goals: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> torch.Tensor | None:
    if hidden is None or previous_goals is None:
        return hidden
    changed = [index for index, (old, new) in enumerate(zip(previous_goals, current_goals)) if old != new]
    if not changed:
        return hidden
    reset = hidden.clone()
    rows = torch.as_tensor(changed, dtype=torch.long, device=reset.device)
    reset.index_fill_(0, rows, 0)
    return reset


@torch.no_grad()
def _burn_in_hidden(
    policy: RecurrentDualTokenPolicy, root: TrainingRoot, radius: int, device: torch.device,
) -> torch.Tensor | None:
    """Rebuild the online recurrent state from real frames before the root."""
    if not root.history:
        return None
    snapshot = ExecutorSnapshot(
        root.world.clone(), [None] * len(root.world.positions), [0] * len(root.world.positions),
        [None] * len(root.world.positions), [0] * len(root.world.positions),
    )
    hidden = None
    previous_goals = None
    for frame in root.history:
        snapshot.world.positions = list(frame.positions)
        snapshot.world.goals = list(frame.goals)
        hidden = _reset_hidden_on_goal_change(hidden, previous_goals, frame.goals)
        batch = _policy_inputs(snapshot, list(range(len(frame.positions))), radius, device)
        _, hidden = _logits_and_summaries(policy, batch, hidden)
        hidden = hidden.detach()
        previous_goals = frame.goals
    return _reset_hidden_on_goal_change(hidden, previous_goals, root.world.goals)


@torch.no_grad()
def _reconstruct_behavior_root(
    root: TrainingRoot,
    policy: RecurrentDualTokenPolicy,
    tokenizer: DynamicDualVQVAE,
    radius: int,
    plan_interval: int,
    device: torch.device,
    stop_threshold: float = 0.5,
) -> ExecutorSnapshot:
    """Replay real pre-root frames to recover behavior GRU and active token state."""
    del plan_interval
    count = len(root.world.positions)
    snapshot = ExecutorSnapshot(
        root.world.clone(), [None] * count, [0] * count, [None] * count, [0] * count,
        clock=root.history[0].tick if root.history else root.clock,
    )
    hidden = None
    previous_goals = None
    for frame_index, frame in enumerate(root.history):
        snapshot.clock = frame.tick
        snapshot.world.positions = list(frame.positions)
        snapshot.world.goals = list(frame.goals)
        hidden = _reset_hidden_on_goal_change(hidden, previous_goals, frame.goals)
        all_agents = list(range(count))
        full_batch = _policy_inputs(snapshot, all_agents, radius, device)
        logits, states, stop_logits = policy(
            full_batch["patch"], full_batch["goal"], full_batch["dynamic"],
            full_batch["distance"], hidden=hidden, return_state=True,
        )
        hidden = states.detach()
        # Stepwise per-tick semantics, mirroring the online controller: the
        # stop head may end a running token on this tick's states, idle
        # agents decide immediately (no plan boundary), then each surviving
        # running token gets one decoded atom appended before execution.
        _stop_completed(snapshot, stop_logits, stop_threshold, tokenizer.config.max_len)
        decisions = _decision_agents(snapshot, tokenizer.config.max_len)
        if decisions:
            rows = torch.as_tensor(decisions, dtype=torch.long, device=device)
            decision_batch = {name: value.index_select(0, rows) for name, value in full_batch.items()}
            _issue_codes(
                snapshot, decisions, logits.index_select(0, rows).argmax(-1), tokenizer,
                decision_batch, states.index_select(0, rows),
            )
        _append_running_steps(snapshot, all_agents, tokenizer, full_batch, states)
        proposed = [
            WAIT if actions is None or snapshot.cursors[agent] >= len(actions)
            else actions[snapshot.cursors[agent]]
            for agent, actions in enumerate(snapshot.active_actions)
        ]
        projected, interventions = _project_with_reservation_pibt(snapshot, proposed)
        next_frame = root.history[frame_index + 1] if frame_index + 1 < len(root.history) else None
        next_positions = root.world.positions if next_frame is None else next_frame.positions
        next_goals = root.world.goals if next_frame is None else next_frame.goals
        for agent, actual in enumerate(frame.actions):
            actions = snapshot.active_actions[agent]
            if actions is None:
                continue
            expected = actions[snapshot.cursors[agent]]
            if agent in interventions or actual != expected or actual != projected[agent]:
                snapshot.interventions_since_boundary += 1
                _finalize(snapshot, agent, "interrupted", tokenizer.config.max_len)
                continue
            snapshot.cursors[agent] += 1
            if next_goals[agent] != frame.goals[agent] or next_positions[agent] == frame.goals[agent]:
                _finalize(snapshot, agent, "completed", tokenizer.config.max_len)
        snapshot.clock = frame.tick + 1
        previous_goals = frame.goals
    snapshot.world = root.world.clone()
    snapshot.clock = root.clock
    snapshot.recurrent_hidden = _reset_hidden_on_goal_change(
        hidden, previous_goals, root.world.goals,
    )
    return snapshot


def _finalize(snapshot: ExecutorSnapshot, agent: int, status: str, max_len: int) -> None:
    del status, max_len
    snapshot.active_actions[agent] = None
    snapshot.active_codes[agent] = None
    snapshot.active_starts[agent] = 0
    snapshot.cursors[agent] = 0


def _decision_agents(snapshot: ExecutorSnapshot, max_len: int, plan_interval: int = 5) -> list[int]:
    """Idle agents that decide this tick (stepwise semantics).

    An agent with no active token — never issued, ended by the stop head
    (the caller checks this tick's stop logits first), or interrupted by the
    safety executor — decides immediately; there is no plan boundary. A
    running token awaiting its next appended atom (cursor == len) is NOT
    idle: only the stop head ends tokens, never cursor exhaustion.
    """
    del max_len, plan_interval
    return [
        agent for agent, actions in enumerate(snapshot.active_actions)
        if actions is None and not snapshot.world.exhausted[agent]
    ]


def _stop_completed(
    snapshot: ExecutorSnapshot, stop_logits: torch.Tensor, threshold: float, max_len: int,
) -> list[int]:
    """Finalize running tokens whose stop head fires on this tick's states.

    Returns the agents whose stop decision fired this tick (used by the
    CTDE rollouts to train the stop head with the token's advantage).
    """
    stopped: list[int] = []
    for agent, actions in enumerate(snapshot.active_actions):
        if actions is not None and float(torch.sigmoid(stop_logits[agent].detach())) > threshold:
            _finalize(snapshot, agent, "completed", max_len)
            stopped.append(agent)
    return stopped


@torch.no_grad()
def _append_running_steps(
    snapshot: ExecutorSnapshot, agents: list[int], tokenizer: DynamicDualVQVAE,
    batch: dict[str, torch.Tensor], states: torch.Tensor,
) -> None:
    """Append one decoded atom to each running token this tick.

    A running token has executed all committed atoms (cursor == len); its
    next atom is decoded from the current tick's frame and GRU state,
    conditioned on the token's own code — the training image of online
    stepwise decoding. Tokens whose decoded atom is statically illegal are
    finalized; the PIBT executor carries them this tick.
    """
    running = [
        agent for agent in agents
        if snapshot.active_actions[agent] is not None
        and snapshot.cursors[agent] >= len(snapshot.active_actions[agent])
    ]
    if not running:
        return
    rows = torch.as_tensor(running, dtype=torch.long, device=states.device)
    codes = torch.as_tensor(
        [snapshot.active_codes[agent] for agent in running],
        dtype=torch.long, device=states.device,
    )
    gc, cc = tokenizer.split_codes(codes)
    logits = tokenizer.decode_step(
        batch["patch"].index_select(0, rows),
        batch["distance"].index_select(0, rows),
        tokenizer.geometry_codebook(gc), tokenizer.coordination_codebook(cc),
        dynamic=batch["dynamic"].index_select(0, rows),
        recurrent_context=states.index_select(0, rows),
    )
    for row, agent in enumerate(running):
        action = int(logits[row].argmax(-1))
        if not _valid_atomic_action(snapshot, agent, action):
            _finalize(snapshot, agent, "interrupted", tokenizer.config.max_len)
            continue
        snapshot.active_actions[agent] = snapshot.active_actions[agent] + (action,)


def _sampling_quotas(limit: int, sampling: dict) -> dict[str, int]:
    """Largest-remainder quotas; exploration wins exact fractional ties."""
    names = ("decision_boundary", "stalled", "random")
    weights = np.asarray([float(sampling.get(name, value)) for name, value in zip(
        names, (0.60, 0.30, 0.10)
    )], dtype=np.float64)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("grpo.agent_sampling weights must be non-negative and sum to one")
    exact = limit * weights
    quotas = np.floor(exact).astype(np.int64)
    # For the default 16-way 60/30/10 split, boundary and random both have a
    # .6 remainder. Give the exact tie to exploration, yielding the specified
    # 9/5/2 allocation instead of depending on floating-point/array order.
    tie_priority = {"random": 0, "stalled": 1, "decision_boundary": 2}
    order = sorted(
        range(len(names)),
        key=lambda index: (-round(float(exact[index] - quotas[index]), 12), tie_priority[names[index]]),
    )
    for index in order[:limit - int(quotas.sum())]:
        quotas[index] += 1
    return dict(zip(names, (int(value) for value in quotas)))


def _select_sampled_agents(
    snapshot: ExecutorSnapshot,
    decision_agents: list[int],
    limit: int,
    stall_threshold: int,
    sampling: dict,
    rng: random.Random | None = None,
) -> tuple[list[int], dict[str, int]]:
    """Select stalled, ordinary-boundary, then random agents without replacement."""
    rng = rng or random
    decisions = list(dict.fromkeys(decision_agents))
    if limit <= 0:
        raise ValueError("grpo.sampled_agents_per_root must be positive")
    if len(decisions) <= limit:
        stalled_count = sum(snapshot.world.stall_ticks[a] >= stall_threshold for a in decisions)
        return decisions, {
            "stalled": stalled_count,
            "decision_boundary": len(decisions) - stalled_count,
            "random": 0,
        }
    quotas = _sampling_quotas(limit, sampling)
    stalled = [a for a in decisions if snapshot.world.stall_ticks[a] >= stall_threshold]
    boundary = [a for a in decisions if snapshot.world.stall_ticks[a] < stall_threshold]
    rng.shuffle(stalled)
    rng.shuffle(boundary)
    selected: list[int] = []
    counts = {"stalled": 0, "decision_boundary": 0, "random": 0}

    take = min(len(stalled), quotas["stalled"])
    selected.extend(stalled[:take]); counts["stalled"] = take
    boundary_budget = quotas["decision_boundary"] + (quotas["stalled"] - take)
    available_boundary = [a for a in boundary if a not in selected]
    take = min(len(available_boundary), boundary_budget)
    selected.extend(available_boundary[:take]); counts["decision_boundary"] = take

    high_value_target = quotas["stalled"] + quotas["decision_boundary"]
    if len(selected) < high_value_target:
        stalled_refill = [a for a in stalled if a not in selected]
        take = min(len(stalled_refill), high_value_target - len(selected))
        selected.extend(stalled_refill[:take]); counts["stalled"] += take

    remaining = [a for a in decisions if a not in selected]
    random_budget = min(quotas["random"], limit - len(selected), len(remaining))
    random_pick = rng.sample(remaining, random_budget)
    selected.extend(random_pick); counts["random"] += random_budget
    remaining = [a for a in remaining if a not in random_pick]
    if len(selected) < limit:
        refill = rng.sample(remaining, min(limit - len(selected), len(remaining)))
        selected.extend(refill); counts["random"] += len(refill)
    return selected, counts


@torch.no_grad()
def _issue_codes(
    snapshot: ExecutorSnapshot, agents: list[int], codes: torch.Tensor,
    tokenizer: DynamicDualVQVAE, batch: dict[str, torch.Tensor], summaries: torch.Tensor,
) -> None:
    """Commit a one-atom token: stepwise decoding decodes only the first step."""
    gc, cc = tokenizer.split_codes(codes)
    first_logits = tokenizer.decode_step(
        batch["patch"], batch["distance"],
        tokenizer.geometry_codebook(gc), tokenizer.coordination_codebook(cc),
        dynamic=batch["dynamic"], recurrent_context=summaries,
    )
    first_actions = first_logits.argmax(-1)
    for row, agent in enumerate(agents):
        if not _valid_atomic_action(snapshot, agent, int(first_actions[row])):
            continue  # idle this tick; the PIBT executor carries it
        snapshot.active_actions[agent] = (int(first_actions[row]),)
        snapshot.active_codes[agent] = int(codes[row])
        snapshot.active_starts[agent] = snapshot.world._distance(agent, snapshot.world.positions[agent])
        snapshot.cursors[agent] = 0


def _priority(snapshot: ExecutorSnapshot, agent: int) -> tuple[int, int]:
    return snapshot.world.goal_ages[agent], -agent


def _valid_atomic_action(snapshot: ExecutorSnapshot, agent: int, action: int) -> bool:
    if action not in ACTION_TO_DELTA:
        return False
    destination = apply_action(snapshot.world.positions[agent], action)
    return (
        0 <= destination[0] < snapshot.world.grid.shape[0]
        and 0 <= destination[1] < snapshot.world.grid.shape[1]
        and snapshot.world.grid[destination] == 0
    )


def _pibt_actions(snapshot: ExecutorSnapshot, agent: int) -> list[int]:
    goal = snapshot.world.goals[agent]
    field = snapshot.world.distance_fields[goal]
    position = snapshot.world.positions[agent]

    def progress(action: int) -> tuple[float, int]:
        destination = apply_action(position, action)
        if not _valid_atomic_action(snapshot, agent, action):
            return -float("inf"), -action
        before, after = int(field[position]), int(field[destination])
        limit = np.iinfo(np.int32).max
        value = 0.0 if before >= limit or after >= limit else float(before - after)
        return value, -action

    # ReservationTable models only dynamic vertex/edge conflicts. Remove
    # static-invalid moves here so recursive PIBT backtracking can never use
    # an obstacle or out-of-bounds action as an apparent escape route.
    moves = [
        action for action in ACTION_TO_DELTA
        if action != WAIT and _valid_atomic_action(snapshot, agent, action)
    ]
    moves.sort(key=progress, reverse=True)
    return moves + ([WAIT] if _valid_atomic_action(snapshot, agent, WAIT) else [])


def _project_with_reservation_pibt(
    snapshot: ExecutorSnapshot,
    proposed: list[int],
) -> tuple[list[int], set[int]]:
    """Project token intents exactly before the environment update.

    This mirrors the online async-top1 executor: agents whose tokens end before
    the next issue boundary keep taking one-step PIBT actions, non-conflicting
    active intents are inserted by task-age priority, and rejected intents
    recursively inherit priority through a local PIBT component. A
    component-wide WAIT is the final collision-free fallback.
    """
    count = len(snapshot.world.positions)
    table = ReservationTable()
    fallback: set[int] = set()
    accepted: dict[int, int] = {}
    active = {agent for agent, actions in enumerate(snapshot.active_actions) if actions is not None}

    # Idle agents are controlled by PIBT on every non-policy tick. This is
    # also used when a decoded token has no statically safe first action.
    fallback.update(agent for agent in range(count) if agent not in active)
    for agent in sorted(active, key=lambda item: _priority(snapshot, item), reverse=True):
        action = proposed[agent]
        if not _valid_atomic_action(snapshot, agent, action):
            fallback.add(agent)
            continue
        position = snapshot.world.positions[agent]
        path = [position, apply_action(position, action)]
        if table.replace_plan(agent, snapshot.clock, path):
            fallback.add(agent)
        else:
            accepted[agent] = action

    interventions: set[int] = set(fallback)
    pibt_assigned: set[int] = set()
    visiting: set[int] = set()

    def assign(agent: int, root_priority: tuple[int, int]) -> bool:
        nonlocal table, accepted, pibt_assigned, interventions
        if agent in pibt_assigned:
            return True
        if agent in visiting:
            return False
        visiting.add(agent)
        table.release(agent)
        for action in _pibt_actions(snapshot, agent):
            table_before = copy.deepcopy(table)
            accepted_before = dict(accepted)
            assigned_before = set(pibt_assigned)
            interventions_before = set(interventions)
            position = snapshot.world.positions[agent]
            path = [position, apply_action(position, action)]
            conflicts = table.conflicts(agent, snapshot.clock, path)
            owners = {conflict.other_agent for conflict in conflicts}
            if any(owner in visiting or _priority(snapshot, owner) >= root_priority for owner in owners):
                table = table_before
                accepted = accepted_before
                pibt_assigned = assigned_before
                interventions = interventions_before
                continue
            if all(assign(owner, root_priority) for owner in sorted(
                owners, key=lambda item: _priority(snapshot, item), reverse=True
            )):
                if not table.conflicts(agent, snapshot.clock, path) and not table.replace_plan(
                    agent, snapshot.clock, path
                ):
                    accepted[agent] = action
                    pibt_assigned.add(agent)
                    interventions.add(agent)
                    visiting.remove(agent)
                    return True
            table = table_before
            accepted = accepted_before
            pibt_assigned = assigned_before
            interventions = interventions_before
        visiting.remove(agent)
        return False

    def component_wait(root: int) -> None:
        component: set[int] = set()
        pending = [root]
        while pending:
            agent = pending.pop()
            if agent in component:
                continue
            conflicts = table.hold_conflicts(
                agent, snapshot.clock, snapshot.world.positions[agent]
            )
            component.add(agent)
            table.release(agent)
            pending.extend(conflict.other_agent for conflict in conflicts)
        for agent in sorted(component):
            position = snapshot.world.positions[agent]
            conflicts = table.replace_plan(agent, snapshot.clock, [position, position])
            if conflicts:
                raise RuntimeError("PIBT component WAIT is not collision-free")
            accepted[agent] = WAIT
        interventions.update(component)
        pibt_assigned.update(component)

    for root in sorted(fallback, key=lambda item: _priority(snapshot, item), reverse=True):
        if root in pibt_assigned:
            continue
        if not assign(root, _priority(snapshot, root)):
            component_wait(root)

    actions = [accepted.get(agent, WAIT) for agent in range(count)]
    return actions, interventions


def _safe_executor_tick(
    snapshot: ExecutorSnapshot,
    proposed: list[int],
    max_len: int,
    stall_threshold: int,
) -> RolloutStats:
    actions, interventions = _project_with_reservation_pibt(snapshot, proposed)
    for agent in interventions:
        if snapshot.active_actions[agent] is not None:
            _finalize(snapshot, agent, "interrupted", max_len)
    for agent, action in enumerate(actions):
        if agent in interventions or snapshot.active_actions[agent] is None:
            continue
        expected = snapshot.active_actions[agent][snapshot.cursors[agent]]
        if action != expected:
            raise RuntimeError("safe executor changed an action without recording an intervention")
        snapshot.cursors[agent] += 1
    _, stats = snapshot.world.step(actions, stall_threshold, interventions)
    for agent in stats.completed_agents:
        _finalize(snapshot, agent, "interrupted", max_len)
    if snapshot.recurrent_hidden is not None and stats.completed_agents:
        hidden = snapshot.recurrent_hidden.clone()
        rows = torch.as_tensor(stats.completed_agents, dtype=torch.long, device=hidden.device)
        hidden.index_fill_(0, rows, 0)
        snapshot.recurrent_hidden = hidden
    snapshot.clock += 1
    snapshot.interventions_since_boundary += stats.safety_interventions
    return stats


@torch.no_grad()
def _rollout(
    snapshot: ExecutorSnapshot, branch_agents: list[int], branch_codes: torch.Tensor,
    policy: RecurrentDualTokenPolicy, tokenizer: DynamicDualVQVAE, radius: int, horizon: int,
    stall_threshold: int, plan_interval: int, device: torch.device,
    stop_threshold: float = 0.5,
) -> RolloutStats:
    count = len(snapshot.world.positions)
    total = RolloutStats(
        per_agent_completion=np.zeros(count, dtype=np.float32),
        per_agent_progress=np.zeros(count, dtype=np.float32),
        per_agent_safety_intervention=np.zeros(count, dtype=np.float32),
        per_agent_stall=np.zeros(count, dtype=np.float32),
    )
    first = True
    for _ in range(horizon):
        all_agents = list(range(count))
        full_batch = _policy_inputs(snapshot, all_agents, radius, device)
        logits_all, states_all, stop_all = policy(
            full_batch["patch"], full_batch["goal"], full_batch["dynamic"], full_batch["distance"],
            hidden=snapshot.recurrent_hidden, return_state=True,
        )
        snapshot.recurrent_hidden = states_all.detach()
        _stop_completed(snapshot, stop_all, stop_threshold, tokenizer.config.max_len)
        decisions = _decision_agents(snapshot, tokenizer.config.max_len, plan_interval)
        if decisions:
            rows = torch.tensor(decisions, device=device)
            batch = {name: value.index_select(0, rows) for name, value in full_batch.items()}
            logits, summaries = logits_all.index_select(0, rows), states_all.index_select(0, rows)
            codes = logits.argmax(-1)
            if first:
                codes = codes.clone()
                for branch_row, agent in enumerate(branch_agents):
                    if agent in decisions:
                        codes[decisions.index(agent)] = branch_codes[branch_row]
            _issue_codes(snapshot, decisions, codes, tokenizer, batch, summaries)
        _append_running_steps(snapshot, all_agents, tokenizer, full_batch, states_all)
        first = False
        proposed = [
            WAIT if actions is None or snapshot.cursors[agent] >= len(actions)
            else actions[snapshot.cursors[agent]]
            for agent, actions in enumerate(snapshot.active_actions)
        ]
        stats = _safe_executor_tick(
            snapshot, proposed, tokenizer.config.max_len, stall_threshold
        )
        total.completions += stats.completions
        total.progress += stats.progress
        total.safety_interventions += stats.safety_interventions
        total.stalls += stats.stalls
        total.per_agent_completion += stats.per_agent_completion
        total.per_agent_progress += stats.per_agent_progress
        total.per_agent_safety_intervention += stats.per_agent_safety_intervention
        total.per_agent_stall += stats.per_agent_stall
    return total


def _agent_rewards(stats: RolloutStats, agents: list[int], weights: dict) -> np.ndarray:
    selected = np.asarray(agents, dtype=np.int64)
    return (
        float(weights.get("completion", 8.0)) * stats.per_agent_completion[selected]
        + float(weights.get("progress", 0.25)) * stats.per_agent_progress[selected]
        - float(weights.get("safety_intervention", 3.0))
        * stats.per_agent_safety_intervention[selected]
        - float(weights.get("stall", 0.5)) * stats.per_agent_stall[selected]
    ).astype(np.float32)


def _standardize_agent_rewards(rewards: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Normalize each agent over siblings and make zero-variance columns exact zero."""
    if rewards.ndim != 2:
        raise ValueError("agent rewards must have shape [group_size, selected_agents]")
    centered = rewards - rewards.mean(dim=0, keepdim=True)
    std = rewards.std(dim=0, unbiased=False, keepdim=True)
    normalized = centered / std.clamp_min(epsilon)
    return torch.where(std > epsilon, normalized, torch.zeros_like(normalized))


def train_grpo(
    tokenizer: DynamicDualVQVAE,
    policy_path: Path,
    data_dir: Path,
    run_dir: Path,
    cfg: dict,
    patch_radius: int,
    device: torch.device,
    seed: int,
) -> tuple[Path, dict]:
    """Train independent sampled-agent tokens against counterfactual sibling futures."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    base = load_dynamic_policy(str(policy_path), device)
    if not isinstance(tokenizer, DynamicDualVQVAE):
        raise ValueError("GRPO only supports dynamic_dual tokenizers")
    reference = copy.deepcopy(base).eval()
    checkpoint = run_dir / "models" / "policy_event_grpo.pt"
    training_checkpoint = run_dir / "models" / "policy_event_grpo_training.pt"
    training_state = None
    if bool(cfg.get("resume", True)) and training_checkpoint.exists():
        training_state = torch.load(training_checkpoint, map_location=device, weights_only=True)
    resuming = bool(cfg.get("resume", True)) and (training_state is not None or checkpoint.exists())
    if resuming:
        if training_state is not None and "state_dict" in training_state:
            policy = copy.deepcopy(base)
            policy.load_state_dict(training_state["state_dict"])
            policy.to(device).eval()
        else:
            policy = load_dynamic_policy(str(checkpoint), device)
        if policy.config != base.config:
            raise ValueError("GRPO resume checkpoint does not match the configured supervised policy")
    else:
        policy = copy.deepcopy(base).eval()
    group_size = int(cfg.get("group_size", 8))
    horizon = int(cfg.get("rollout_horizon", 64))
    plan_interval = int(cfg.get("plan_interval", 5))
    stop_threshold = float(cfg.get("stop_threshold", 0.5))
    roots = _load_training_roots(
        data_dir, int(cfg["train_num_agents"]), int(cfg.get("state_stride", 8)),
        int(cfg.get("gru_burn_in_ticks", 16)), plan_interval,
    )
    sampled_limit = int(cfg.get("sampled_agents_per_root", 16))
    sampling_cfg = cfg.get("agent_sampling", {})
    backbone = list(policy.shared_context.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    # The stop head is frozen during RL: decision timing is set by SFT; RL
    # optimizes only the code distribution. Joint stop optimization is a
    # later extension.
    stop_head_ids = {id(parameter) for parameter in policy.stop_head.parameters()}
    heads = [
        parameter for parameter in policy.parameters()
        if id(parameter) not in backbone_ids and id(parameter) not in stop_head_ids
    ]
    optimizer = torch.optim.Adam([
        {"params": backbone, "lr": float(cfg.get("learning_rate", 1e-5)) * float(cfg.get("backbone_lr_scale", .1))},
        {"params": heads, "lr": float(cfg.get("learning_rate", 1e-5))},
    ])
    if training_state is not None and "optimizer_state" in training_state:
        optimizer.load_state_dict(training_state["optimizer_state"])
        optimizer.param_groups[0]["lr"] = (
            float(cfg.get("learning_rate", 1e-5)) * float(cfg.get("backbone_lr_scale", .1))
        )
        optimizer.param_groups[1]["lr"] = float(cfg.get("learning_rate", 1e-5))
    clip = float(cfg.get("clip_epsilon", 0.2)); beta = float(cfg.get("kl_beta", 0.01))
    reward_weights = cfg.get("reward", {})
    metrics_path = run_dir / "metrics" / "grpo.json"
    metrics = []
    start_iteration = 1
    if resuming and metrics_path.exists():
        previous = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics = list(previous.get("iterations", []))
    if training_state is not None and "metrics" in training_state:
        metrics = list(training_state["metrics"])
    if training_state is not None and "state_dict" in training_state:
        start_iteration = int(training_state["iteration"]) + 1
    elif metrics:
        start_iteration = int(metrics[-1]["iteration"]) + 1
    if start_iteration > 1:
        random.seed(seed + start_iteration - 1)
        np.random.seed(seed + start_iteration - 1)
        torch.manual_seed(seed + start_iteration - 1)
    for iteration in range(start_iteration, int(cfg.get("iterations", 200)) + 1):
        iteration_start = time.perf_counter()
        # PPO's behavior policy is frozen for the complete sibling group;
        # the KL anchor remains the original supervised policy.
        old_policy = copy.deepcopy(policy).eval()
        root_retries = 0
        for root_sample in random.sample(roots, len(roots)):
            root = _reconstruct_behavior_root(
                root_sample, old_policy, tokenizer, patch_radius, plan_interval, device,
                stop_threshold=stop_threshold,
            )
            decision_set = _decision_agents(root, tokenizer.config.max_len, plan_interval)
            if decision_set:
                break
            root_retries += 1
        else:
            raise RuntimeError("no reconstructed GRPO root has an eligible decision agent")
        agents, sampled_counts = _select_sampled_agents(
            root, decision_set, sampled_limit, int(cfg.get("stall_threshold", 4)), sampling_cfg,
        )
        batch = _policy_inputs(root, agents, patch_radius, device)
        with torch.no_grad():
            old_hidden = root.recurrent_hidden
            reference_hidden = _burn_in_hidden(reference, root_sample, patch_radius, device)
            selected_rows = torch.as_tensor(agents, dtype=torch.long, device=device)
            selected_old_hidden = None if old_hidden is None else old_hidden.index_select(0, selected_rows)
            selected_reference_hidden = (
                None if reference_hidden is None else reference_hidden.index_select(0, selected_rows)
            )
            old_logits = _logits(old_policy, batch, selected_old_hidden)
            reference_logits, reference_summary = _logits_and_summaries(
                reference, batch, selected_reference_hidden,
            )
            old_dist = torch.distributions.Categorical(logits=old_logits)
            sampled_codes = old_dist.sample((group_size,))
            old_logp = old_dist.log_prob(sampled_codes)
            agent_rewards = []
            raw = []
            for codes in sampled_codes:
                sibling = root.clone()
                sibling.recurrent_hidden = None if old_hidden is None else old_hidden.clone()
                stats = _rollout(
                    sibling, agents, codes, old_policy, tokenizer, patch_radius, horizon,
                    int(cfg.get("stall_threshold", 4)), plan_interval, device,
                    stop_threshold=stop_threshold,
                )
                agent_rewards.append(_agent_rewards(stats, agents, reward_weights))
                raw.append(stats)
            agent_rewards_t = torch.from_numpy(np.stack(agent_rewards)).to(device)
            advantages = _standardize_agent_rewards(agent_rewards_t)
            greedy_codes = old_logits.argmax(-1)
            greedy_sibling = root.clone()
            greedy_sibling.recurrent_hidden = None if old_hidden is None else old_hidden.clone()
            greedy_stats = _rollout(
                greedy_sibling, agents, greedy_codes, old_policy, tokenizer,
                patch_radius, horizon, int(cfg.get("stall_threshold", 4)), plan_interval, device,
                stop_threshold=stop_threshold,
            )
            greedy_agent_rewards = torch.from_numpy(
                _agent_rewards(greedy_stats, agents, reward_weights)
            ).to(device)
        for _ in range(int(cfg.get("update_epochs", 1))):
            policy_hidden = _burn_in_hidden(policy, root_sample, patch_radius, device)
            selected_policy_hidden = (
                None if policy_hidden is None else policy_hidden.index_select(0, selected_rows)
            )
            logits, policy_summary = _logits_and_summaries(policy, batch, selected_policy_hidden)
            context_anchor = nn.functional.mse_loss(policy_summary, reference_summary)
            distribution = torch.distributions.Categorical(logits=logits)
            logp = distribution.log_prob(sampled_codes)
            ratio = (logp - old_logp).exp()
            surrogate = torch.minimum(
                ratio * advantages,
                ratio.clamp(1 - clip, 1 + clip) * advantages,
            )
            ref_log_probs = torch.log_softmax(reference_logits, -1)
            policy_log_probs = torch.log_softmax(logits, -1)
            kl = (policy_log_probs.exp() * (policy_log_probs - ref_log_probs)).sum(-1).mean()
            loss = (
                -surrogate.mean() + beta * kl
                + float(cfg.get("context_anchor_weight", 0.01)) * context_anchor
            )
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), float(cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
        selected = np.asarray(agents, dtype=np.int64)
        completion = np.stack([x.per_agent_completion[selected] for x in raw])
        progress = np.stack([x.per_agent_progress[selected] for x in raw])
        safety = np.stack([x.per_agent_safety_intervention[selected] for x in raw])
        stalls = np.stack([x.per_agent_stall[selected] for x in raw])
        with torch.no_grad():
            entropy = distribution.entropy().mean()
            clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()
            reward_std_by_agent = agent_rewards_t.std(dim=0, unbiased=False)
            effective_fraction = (reward_std_by_agent > 1e-6).float().mean()
            win_rate = (agent_rewards_t > greedy_agent_rewards[None, :]).float().mean()
        row = {
            "iteration": iteration,
            "learning_rate": float(cfg.get("learning_rate", 1e-5)),
            "loss": float(loss.detach()),
            "reward_mean": float(agent_rewards_t.mean()),
            "reward_std": float(agent_rewards_t.std(unbiased=False)),
            "completion_mean": float(completion.mean()),
            "progress_mean": float(progress.mean()),
            "stall_mean": float(stalls.mean()),
            "safety_intervention_mean": float(safety.mean()),
            "decision_agents": len(decision_set),
            "sampled_agents": len(agents),
            "sampled_decision_boundary": sampled_counts["decision_boundary"],
            "sampled_stalled": sampled_counts["stalled"],
            "sampled_random": sampled_counts["random"],
            "sampled_vs_greedy_agent_win_rate": float(win_rate),
            "effective_advantage_agent_fraction": float(effective_fraction),
            "policy_entropy": float(entropy),
            "clip_fraction": float(clip_fraction),
            "kl": float(kl.detach()),
            "context_anchor": float(context_anchor.detach()),
            "root_retries": root_retries,
            "iteration_runtime": time.perf_counter() - iteration_start,
        }
        metrics.append(row)
        print(json.dumps(row))
        save_every = int(cfg.get("save_every", 25))
        if save_every > 0 and iteration % save_every == 0:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(policy.checkpoint(), checkpoint.with_name(f"{checkpoint.stem}_iter{iteration:04d}.pt"))
            torch.save({
                "iteration": iteration,
                "state_dict": policy.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "metrics": metrics,
            }, training_checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.checkpoint(), checkpoint)
    final_iteration = int(metrics[-1]["iteration"]) if metrics else 0
    torch.save({
        "iteration": final_iteration,
        "state_dict": policy.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
    }, training_checkpoint)
    result = {"config": cfg, "iterations": metrics, "checkpoint": str(checkpoint)}
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
