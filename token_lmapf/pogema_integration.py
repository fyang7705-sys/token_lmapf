from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .constants import ACTION_TO_DELTA, WAIT, apply_action
from .geometry import distance_field, distance_patch_from_field, route_patch_from_field
from .models import load_policy, load_tokenizer
from .reservation import ReservationTable

try:
    from pogema_toolbox.algorithm_config import AlgoBase
    from pydantic import Extra
except ImportError:  # Allows the core package to run without optional benchmark dependencies.
    AlgoBase = object  # type: ignore[assignment,misc]
    Extra = None  # type: ignore[assignment]


if Extra is not None:
    class TokenLMAPFConfig(AlgoBase, extra=Extra.forbid):
        name: Literal["TokenLMAPF"] = "TokenLMAPF"
        tokenizer_path: str
        policy_path: str
        patch_radius: int = 5
        top_k: int = 8
        length_bonus: float = 0.15
        static_safe_decode: bool = True
        device: str = "auto"
else:
    class TokenLMAPFConfig:  # pragma: no cover - documentation fallback
        pass


def _device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))


class TokenLMAPFInference:
    """POGEMA Toolbox-compatible asynchronous Token policy inference class."""

    def __init__(self, cfg: TokenLMAPFConfig):
        self.cfg = cfg
        self.device = _device(cfg.device)
        self.tokenizer = load_tokenizer(str(Path(cfg.tokenizer_path).resolve()), self.device)
        self.policy = load_policy(str(Path(cfg.policy_path).resolve()), self.device)
        self.reset_states()

    def reset_states(self) -> None:
        self.queues: list[list[int]] = []
        self.positions: list[tuple[int, int]] = []
        self.origins: list[tuple[int, int]] = []
        self.goals: list[tuple[int, int] | None] = []
        self.target_streams: list[list[tuple[int, int]]] = []
        self.target_indices: list[int] = []
        self.reservations = ReservationTable()
        self.clock = 0
        self.decisions = 0
        self.fallbacks = 0
        self.interruptions = 0
        self.committed_lengths: list[int] = []
        self.position_mismatches = 0
        self.goal_changes = 0
        self.static_rejections = 0
        self.occupancy_rejections = 0
        self.reservation_rejections = 0
        self.wait_rejections = 0
        self.shielded_agents = 0
        self.global_guidance_uses = 0
        self.global_distance_fields: dict[tuple[int, int], np.ndarray] = {}
        self.global_distance_field_cache_misses = 0

    def after_reset(self) -> None:
        pass

    def after_step(self, dones) -> None:
        pass

    def _initialize(self, observations: list[dict]) -> None:
        self.queues = [[] for _ in observations]
        self.goals = [None for _ in observations]
        self.target_streams = []
        self.target_indices = []
        self.positions = []
        self.origins = []
        for obs in observations:
            if {"global_xy", "global_target_xy"}.issubset(obs):
                # The benchmark wrapper supplies the authoritative global
                # frame.  Keep reservations in this shared frame; assigning a
                # private translated frame per agent prevents inter-agent
                # reservations from ever meeting.
                position = tuple(int(v) for v in obs["global_xy"])
                goal = tuple(int(v) for v in obs["global_target_xy"])
                self.origins.append((0, 0))
                self.positions.append(position)
                self.target_streams.append([goal])
                self.target_indices.append(0)
                continue
            relative_goal = tuple(int(v) for v in obs["target_xy"])
            relative_position = tuple(int(v) for v in obs.get("xy", (0, 0)))
            if "global_lifelong_targets_xy" in obs:
                stream = [tuple(int(v) for v in goal) for goal in obs["global_lifelong_targets_xy"]]
                first_goal = stream[0]
                origin = (first_goal[0] - relative_goal[0], first_goal[1] - relative_goal[1])
                self.origins.append(origin)
                self.positions.append((origin[0] + relative_position[0], origin[1] + relative_position[1]))
                self.target_streams.append(stream)
                self.target_indices.append(0)
            else:
                # POMAPF observations are agent-centered. A unique translated
                # frame is sufficient when global coordinates are unavailable.
                origin = (len(self.positions) * 10_000, 0)
                self.origins.append(origin)
                self.positions.append((origin[0] + relative_position[0], origin[1] + relative_position[1]))
                self.target_streams.append([])
                self.target_indices.append(0)

    def _synchronize(self, agent: int, obs: dict) -> tuple[tuple[int, int], tuple[int, int]]:
        if {"global_xy", "global_target_xy"}.issubset(obs):
            return (
                tuple(int(v) for v in obs["global_xy"]),
                tuple(int(v) for v in obs["global_target_xy"]),
            )
        origin = self.origins[agent]
        relative_position = tuple(int(v) for v in obs.get("xy", (0, 0)))
        relative_goal = tuple(int(v) for v in obs["target_xy"])
        position = (origin[0] + relative_position[0], origin[1] + relative_position[1])
        goal = (origin[0] + relative_goal[0], origin[1] + relative_goal[1])
        return position, goal

    def _local_path(self, obstacles: np.ndarray, actions: list[int]) -> list[tuple[int, int]] | None:
        radius = self.cfg.patch_radius
        relative = (0, 0)
        path = [relative]
        for action in actions:
            relative = apply_action(relative, action)
            x, y = relative[0] + radius, relative[1] + radius
            if not (0 <= x < obstacles.shape[0] and 0 <= y < obstacles.shape[1]) or int(obstacles[x, y]) != 0:
                return None
            path.append(relative)
        return path

    def _fallback(self, obs: dict) -> int:
        obstacles = np.asarray(obs["obstacles"])
        agents = np.asarray(obs["agents"])
        radius = self.cfg.patch_radius
        goal = tuple(int(target - current) for target, current in zip(obs["target_xy"], obs.get("xy", (0, 0))))
        choices = []
        for action, delta in ACTION_TO_DELTA.items():
            x, y = radius + delta[0], radius + delta[1]
            if int(obstacles[x, y]) == 0 and (action == WAIT or int(agents[x, y]) == 0):
                distance = abs(goal[0] - delta[0]) + abs(goal[1] - delta[1])
                choices.append((distance, action == WAIT, action))
        return min(choices)[2] if choices else WAIT

    def _shield_actions(self, actions: list[int]) -> tuple[list[int], set[int]]:
        """Project the joint primitive action onto a vertex/swap-conflict-free set."""
        projected = list(actions)
        changed: set[int] = set()
        for _ in range(len(actions) + 1):
            destinations = [apply_action(position, action) for position, action in zip(self.positions, projected)]
            conflicts: set[int] = set()
            groups: dict[tuple[int, int], list[int]] = {}
            for agent, destination in enumerate(destinations):
                groups.setdefault(destination, []).append(agent)
            for group in groups.values():
                if len(group) > 1:
                    conflicts.update(group)
            for i in range(len(actions)):
                for j in range(i + 1, len(actions)):
                    if destinations[i] == self.positions[j] and destinations[j] == self.positions[i] and self.positions[i] != self.positions[j]:
                        conflicts.update((i, j))
            if not conflicts:
                break
            new_conflicts = {agent for agent in conflicts if projected[agent] != WAIT}
            if not new_conflicts:
                break
            for agent in new_conflicts:
                projected[agent] = WAIT
                changed.add(agent)
        return projected, changed

    def _guidance_channels(self, obs: dict, patch_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Follower route plus MAPF-GPT cost-to-go guidance, projected to local FOV."""
        if {"global_obstacles", "global_xy", "global_target_xy"}.issubset(obs):
            grid = np.asarray(obs["global_obstacles"], dtype=np.uint8)
            start = tuple(int(v) for v in obs["global_xy"])
            goal = tuple(int(v) for v in obs["global_target_xy"])
            field = self.global_distance_fields.get(goal)
            if field is None:
                field = distance_field(grid, goal)
                self.global_distance_fields[goal] = field
                self.global_distance_field_cache_misses += 1
            route = route_patch_from_field(grid, field, start, self.cfg.patch_radius)
            distance = distance_patch_from_field(field, start, self.cfg.patch_radius)
            if route.shape == patch_shape and distance.shape == patch_shape:
                self.global_guidance_uses += 1
                return route, distance
        zeros = np.zeros(patch_shape, dtype=np.float32)
        return zeros, zeros

    @torch.no_grad()
    def _candidates(self, obs: dict, agent: int) -> list[tuple[int, list[int]]]:
        patch_np = np.asarray(obs["obstacles"], dtype=np.float32)
        agents_np = np.asarray(obs["agents"], dtype=np.float32).copy()
        radius = self.cfg.patch_radius
        agents_np[radius, radius] = 0.0
        reservation_channel = np.zeros_like(patch_np)
        origin = self.positions[agent]
        for (time, position), owner in self.reservations.vertices.items():
            if owner == agent or time <= self.clock:
                continue
            x, y = position[0] - origin[0] + radius, position[1] - origin[1] + radius
            if 0 <= x < patch_np.shape[0] and 0 <= y < patch_np.shape[1]:
                reservation_channel[x, y] = max(reservation_channel[x, y], 1.0 / (time - self.clock))
        patch = torch.from_numpy(patch_np[None, None]).to(self.device)
        dynamic = torch.from_numpy(np.stack([agents_np, reservation_channel])[None]).to(self.device)
        route_np, distance_np = self._guidance_channels(obs, patch_np.shape)
        route = torch.from_numpy(route_np[None, None]).to(self.device)
        distance = torch.from_numpy(distance_np[None, None]).to(self.device)
        relative_goal = [float(target - current) for target, current in zip(obs["target_xy"], obs.get("xy", (0, 0)))]
        goal = torch.tensor([[relative_goal[0] / patch_np.shape[0], relative_goal[1] / patch_np.shape[1]]], device=self.device).clamp(-2, 2)
        logits = self.policy(patch, goal, dynamic, route, distance)
        codes = logits.topk(min(self.cfg.top_k, logits.shape[-1]), dim=-1).indices[0]
        decoded = self.tokenizer.decode_codes(
            patch.expand(len(codes), -1, -1, -1),
            codes,
            static_safe=bool(getattr(self.cfg, "static_safe_decode", True)),
        )
        candidates = [
            (float(logits[0, code]) + self.cfg.length_bonus * max(len(actions) - 1, 0), int(code), actions)
            for code, actions in zip(codes.tolist(), decoded)
        ]
        candidates.sort(reverse=True, key=lambda item: item[0])
        return [(code, actions) for _, code, actions in candidates]

    def act(self, observations, rewards=None, dones=None, info=None, skip_agents=None):
        if not self.queues or observations[0].get("after_reset", False):
            self.reset_states()
            self._initialize(observations)
        self.reservations.clear_before(self.clock + 1)
        for agent, obs in enumerate(observations):
            predicted_position = self.positions[agent]
            actual_position, observed_goal = self._synchronize(agent, obs)
            self.positions[agent] = actual_position
            if actual_position != predicted_position:
                self.position_mismatches += 1
            if self.goals[agent] is not None and observed_goal != self.goals[agent]:
                self.goal_changes += 1
            if self.queues[agent] and (observed_goal != self.goals[agent] or actual_position != predicted_position):
                self.queues[agent].clear()
                self.reservations.release(agent, self.clock + 1)
                self.interruptions += 1
            self.goals[agent] = observed_goal
        occupied = set(self.positions)
        for agent, obs in enumerate(observations):
            if self.queues[agent]:
                continue
            self.decisions += 1
            chosen: list[int] | None = None
            for _, actions in self._candidates(obs, agent):
                if not actions or all(action == WAIT for action in actions):
                    self.wait_rejections += 1
                    continue
                relative_path = self._local_path(np.asarray(obs["obstacles"]), actions)
                if relative_path is None:
                    self.static_rejections += 1
                    continue
                path = [(self.positions[agent][0] + p[0], self.positions[agent][1] + p[1]) for p in relative_path]
                if any(p in occupied - {self.positions[agent]} for p in path[1:]):
                    self.occupancy_rejections += 1
                    continue
                if self.reservations.conflict(agent, self.clock, path) is None:
                    chosen = actions
                    break
                self.reservation_rejections += 1
            if chosen is None:
                self.fallbacks += 1
                chosen = [self._fallback(obs)]
            path = [self.positions[agent]]
            for action in chosen:
                path.append(apply_action(path[-1], action))
            if self.reservations.commit(agent, self.clock, path) is not None:
                chosen = [WAIT]
                path = [self.positions[agent], self.positions[agent]]
                self.reservations.commit(agent, self.clock, path)
            self.queues[agent] = list(chosen)
            self.committed_lengths.append(len(chosen))
        actions = [queue.pop(0) for queue in self.queues]
        actions, shielded = self._shield_actions(actions)
        self.shielded_agents += len(shielded)
        for agent in shielded:
            if self.queues[agent]:
                self.interruptions += 1
            self.queues[agent].clear()
            self.reservations.release(agent, self.clock + 1)
            path = [self.positions[agent], apply_action(self.positions[agent], actions[agent])]
            self.reservations.commit(agent, self.clock, path)
        self.positions = [apply_action(position, action) for position, action in zip(self.positions, actions)]
        self.clock += 1
        return actions

    def get_additional_info(self) -> dict[str, float]:
        return {
            "token_decisions": float(self.decisions),
            "token_fallback_rate": self.fallbacks / max(self.decisions, 1),
            "token_avg_length": float(np.mean(self.committed_lengths)) if self.committed_lengths else 0.0,
            "token_interruptions": float(self.interruptions),
            "token_position_mismatches": float(self.position_mismatches),
            "token_goal_changes": float(self.goal_changes),
            "token_static_rejections": float(self.static_rejections),
            "token_occupancy_rejections": float(self.occupancy_rejections),
            "token_reservation_rejections": float(self.reservation_rejections),
            "token_wait_rejections": float(self.wait_rejections),
            "token_shielded_agents": float(self.shielded_agents),
            "token_global_guidance_uses": float(self.global_guidance_uses),
            "token_distance_field_cache_misses": float(self.global_distance_field_cache_misses),
        }


def register_with_toolbox() -> None:
    """Register Token-LMAPF beside RHCR/LaCAM/Follower in ToolboxRegistry."""
    if Extra is None:
        raise ImportError("Install the 'pogema' extra before registering Token-LMAPF")
    from pogema_toolbox.registry import ToolboxRegistry
    ToolboxRegistry.register_algorithm("TokenLMAPF", TokenLMAPFInference, TokenLMAPFConfig)
