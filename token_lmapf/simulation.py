from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .constants import WAIT, apply_action
from .geometry import distance_field, extract_patch, is_free, shortest_path
from .models import ConditionalVQVAE, TokenPolicy
from .reservation import ReservationTable


XY = tuple[int, int]


class Controller(Protocol):
    name: str

    def candidates(self, grid: np.ndarray, position: XY, goal: XY, positions: list[XY], reservations: ReservationTable, clock: int, agent: int) -> list[tuple[int | None, list[int]]]: ...


class AtomicGreedyController:
    name = "atomic_greedy"

    def candidates(self, grid: np.ndarray, position: XY, goal: XY, positions: list[XY], reservations: ReservationTable, clock: int, agent: int) -> list[tuple[None, list[int]]]:
        path = shortest_path(grid, position, goal)
        if len(path) < 2:
            return [(None, [WAIT])]
        delta = (path[1][0] - position[0], path[1][1] - position[1])
        action = {(-1, 0): 1, (1, 0): 2, (0, -1): 3, (0, 1): 4}.get(delta, WAIT)
        return [(None, [action])]


class LearnedTokenController:
    def __init__(self, name: str, tokenizer: ConditionalVQVAE, policy: TokenPolicy, patch_radius: int, top_k: int, device: torch.device):
        self.name = name
        self.tokenizer = tokenizer
        self.policy = policy
        self.patch_radius = patch_radius
        self.top_k = top_k
        self.device = device

    def _dynamic(self, position: XY, positions: list[XY], reservations: ReservationTable, clock: int, agent: int) -> np.ndarray:
        size = 2 * self.patch_radius + 1
        channels = np.zeros((2, size, size), dtype=np.float32)
        for other, pos in enumerate(positions):
            if other == agent:
                continue
            x, y = pos[0] - position[0] + self.patch_radius, pos[1] - position[1] + self.patch_radius
            if 0 <= x < size and 0 <= y < size:
                channels[0, x, y] = 1.0
        for (time, pos), owner in reservations.vertices.items():
            if owner == agent or time <= clock:
                continue
            x, y = pos[0] - position[0] + self.patch_radius, pos[1] - position[1] + self.patch_radius
            if 0 <= x < size and 0 <= y < size:
                channels[1, x, y] = max(channels[1, x, y], 1.0 / (time - clock))
        return channels

    @torch.no_grad()
    def candidates(self, grid: np.ndarray, position: XY, goal: XY, positions: list[XY], reservations: ReservationTable, clock: int, agent: int) -> list[tuple[int, list[int]]]:
        patch_np = extract_patch(grid, position, self.patch_radius).astype(np.float32)
        patch = torch.from_numpy(patch_np[None, None]).to(self.device)
        dynamic = torch.from_numpy(self._dynamic(position, positions, reservations, clock, agent)[None]).to(self.device)
        scale = float(patch_np.shape[-1])
        goal_delta = torch.tensor([[(goal[0] - position[0]) / scale, (goal[1] - position[1]) / scale]], dtype=torch.float32, device=self.device).clamp(-2, 2)
        logits = self.policy(patch, goal_delta, dynamic)
        codes = logits.topk(min(self.top_k, logits.shape[-1]), dim=-1).indices[0]
        repeated = patch.expand(len(codes), -1, -1, -1)
        sequences = self.tokenizer.decode_codes(repeated, codes)
        return [(int(code), sequence) for code, sequence in zip(codes.tolist(), sequences)]


def _actions_to_path(grid: np.ndarray, start: XY, actions: list[int]) -> list[XY] | None:
    path = [start]
    current = start
    for action in actions:
        current = apply_action(current, action)
        if not is_free(grid, current):
            return None
        path.append(current)
    return path


def _target_stream(agent: dict) -> list[XY]:
    stream: list[XY] = []
    for raw in agent["targets"]:
        target = tuple(raw)
        if not stream or target != stream[-1]:
            stream.append(target)
    return stream or [tuple(agent["positions"][-1])]


@dataclass
class AgentExecution:
    queue: list[int]
    token: int | None = None


def simulate_episode(
    episode: dict,
    controller: Controller,
    steps: int,
    trace: list[dict[str, list[list[int]]]] | None = None,
) -> dict[str, float | str]:
    grid = np.asarray(episode["static_map"], dtype=np.uint8)
    positions: list[XY] = [tuple(agent["positions"][0]) for agent in episode["agents"]]
    streams = [_target_stream(agent) for agent in episode["agents"]]
    distance_fields = {goal: distance_field(grid, goal) for stream in streams for goal in stream}
    stream_index = [0] * len(positions)
    goals = [stream[0] for stream in streams]
    execution = [AgentExecution([]) for _ in positions]
    reservations = ReservationTable()
    collisions = tasks = decisions = fallbacks = interruptions = committed_actions = safety_interventions = 0
    token_lengths: list[int] = []
    atomic = isinstance(controller, AtomicGreedyController)
    if trace is not None:
        trace.append({"positions": [list(position) for position in positions], "goals": [list(goal) for goal in goals]})
    for clock in range(steps):
        reservations.clear_before(clock + 1)
        for agent in range(len(positions)):
            state = execution[agent]
            if state.queue:
                continue
            decisions += 1
            selected: tuple[int | None, list[int], list[XY]] | None = None
            for token, actions in controller.candidates(grid, positions[agent], goals[agent], positions, reservations, clock, agent):
                if not actions:
                    continue
                path = _actions_to_path(grid, positions[agent], actions)
                if path is None:
                    continue
                # A learned macro that never improves goal distance is a valid
                # geometric reconstruction but not a useful control action.
                # Treat it as masked so top-k can try another code or fall back.
                # if token is not None:
                #     distances = distance_fields[goals[agent]]
                #     start_distance = int(distances[positions[agent]])
                #     end_distance = int(distances[path[-1]])
                #     if start_distance > 0 and end_distance >= start_distance:
                #         continue
                # Conservative protection for agents that have not committed yet.
                occupied_by_others = {p for j, p in enumerate(positions) if j != agent}
                if any(pos in occupied_by_others for pos in path[1:]):
                    continue
                if reservations.conflict(agent, clock, path) is None:
                    selected = (token, actions, path)
                    break
            if selected is None:
                fallbacks += int(not atomic)
                fallback = AtomicGreedyController().candidates(grid, positions[agent], goals[agent], positions, reservations, clock, agent)[0][1]
                path = _actions_to_path(grid, positions[agent], fallback)
                occupied = {p for j, p in enumerate(positions) if j != agent}
                if path is None or (path[1] != positions[agent] and path[1] in occupied) or reservations.conflict(agent, clock, path) is not None:
                    fallback, path = [WAIT], [positions[agent], positions[agent]]
                selected = (None, fallback, path)
            token, actions, path = selected
            conflict = reservations.commit(agent, clock, path)
            if conflict is not None:  # commit is atomic; this should be unreachable in a single-threaded evaluator
                actions, path, token = [WAIT], [positions[agent], positions[agent]], None
                reservations.commit(agent, clock, path)
            state.queue = list(actions)
            state.token = token
            token_lengths.append(len(actions))
            committed_actions += len(actions)

        previous = list(positions)
        next_positions = [apply_action(position, state.queue.pop(0)) for position, state in zip(positions, execution)]
        unsafe = len(next_positions) != len(set(next_positions))
        for i in range(len(next_positions)):
            for j in range(i + 1, len(next_positions)):
                if previous[i] == next_positions[j] and previous[j] == next_positions[i] and previous[i] != previous[j]:
                    unsafe = True
        if unsafe:
            # Final physical-step shield. Dynamic target changes can invalidate
            # an older open-loop macro; interrupt all affected commitments and
            # execute a synchronous wait instead of allowing a collision.
            safety_interventions += 1
            next_positions = previous
            for agent, state in enumerate(execution):
                if state.queue:
                    interruptions += 1
                state.queue.clear()
                state.token = None
                reservations.release(agent, from_time=clock + 1)
        positions = next_positions
        for agent, position in enumerate(positions):
            if position != goals[agent]:
                continue
            tasks += 1
            stream_index[agent] = (stream_index[agent] + 1) % len(streams[agent])
            goals[agent] = streams[agent][stream_index[agent]]
            if execution[agent].queue:
                execution[agent].queue.clear()
                execution[agent].token = None
                reservations.release(agent, from_time=clock + 2)
                interruptions += 1
        if trace is not None:
            trace.append({"positions": [list(position) for position in positions], "goals": [list(goal) for goal in goals]})
    return {
        "controller": controller.name,
        "episode_id": episode["episode_id"],
        "map_type": episode["map_type"],
        "tasks_completed": float(tasks),
        "throughput": tasks / max(steps, 1),
        "collisions": float(collisions),
        "high_level_decisions": float(decisions),
        "decisions_per_agent_step": decisions / max(steps * len(positions), 1),
        "decision_reduction": 1.0 - decisions / max(steps * len(positions), 1),
        "fallback_rate": fallbacks / max(decisions, 1),
        "interruptions": float(interruptions),
        "safety_interventions": float(safety_interventions),
        "mean_committed_length": float(np.mean(token_lengths)) if token_lengths else 0.0,
        "committed_primitive_actions": float(committed_actions),
    }
