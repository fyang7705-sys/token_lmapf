from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .constants import ACTION_TO_DELTA, WAIT, apply_action
from .geometry import distance_field, distance_patch_from_field, route_patch_from_successors, route_successor_field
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
        # A small length preference keeps the asynchronous benefit without
        # letting a long, goal-regressing macro outrank a useful short one.
        length_bonus: float = 0.03
        field_progress_weight: float = 0.75
        field_regression_penalty: float = 1.5
        inference_threads: int = 1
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
        if self.device.type == "cpu" and int(cfg.inference_threads) > 0:
            # MAPF decisions use tiny 11x11 tensors.  The default OpenMP pool
            # costs more than these kernels; one thread is measurably faster
            # and makes online timing reproducible.
            torch.set_num_threads(int(cfg.inference_threads))
        self.tokenizer = load_tokenizer(str(Path(cfg.tokenizer_path).resolve()), self.device)
        self.policy = load_policy(str(Path(cfg.policy_path).resolve()), self.device)
        # Token decoding is conditioned only on the static local obstacle
        # patch and a code.  Preserve this cache across episode resets: it is
        # safe across maps because the complete patch bytes are part of the
        # key, and it avoids repeatedly unrolling the autoregressive decoder
        # for common corridor/corner geometries.
        self._decoded_token_cache: dict[tuple[bytes, int], list[int]] = {}
        # Persist static-map guidance across episode resets. The controller is
        # reused by native POGEMA evaluation, while the byte key prevents
        # fields from one map ever being applied to another.
        self._map_guidance_cache: dict[
            tuple[tuple[int, int], bytes], tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]
        ] = {}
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
        self.global_route_successors: dict[tuple[int, int], np.ndarray] = {}
        self.global_distance_field_cache_misses = 0
        self.global_guidance_precomputed = 0
        self.committed_field_progress: list[float] = []
        self.regressing_commitments = 0
        self.decoder_cache_hits = 0
        self.decoder_cache_misses = 0
        # These counters make it explicit that temporal Transformer inputs
        # come from feature cache records, not by re-encoding old patches.
        self.history_feature_cache_reads = 0
        self.history_feature_cache_writes = 0
        self.histories: list[deque[dict]] = []
        self.active_tokens: list[dict | None] = []

    def after_reset(self) -> None:
        pass

    def after_step(self, dones) -> None:
        pass

    def _initialize(self, observations: list[dict]) -> None:
        self.queues = [[] for _ in observations]
        self.histories = [deque(maxlen=self.policy.config.history_length) for _ in observations]
        self.active_tokens = [None for _ in observations]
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
                stream = [tuple(int(v) for v in target) for target in obs.get("global_lifelong_targets_xy", [goal])]
                self.target_streams.append(stream or [goal])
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
        # POGEMA exposes the complete static map and lifelong target streams.
        # Build all goal-conditioned fields before the first decision, so a
        # target switch never triggers a BFS in the control loop.
        for obs in observations:
            if "global_obstacles" not in obs:
                continue
            grid = np.asarray(obs["global_obstacles"], dtype=np.uint8)
            targets = {goal for stream in self.target_streams for goal in stream}
            if "global_target_xy" in obs:
                targets.add(tuple(int(v) for v in obs["global_target_xy"]))
            self._precompute_guidance(grid, targets)
            break

    def _precompute_guidance(self, grid: np.ndarray, targets: set[tuple[int, int]]) -> None:
        map_key = (tuple(int(value) for value in grid.shape), grid.tobytes())
        fields, successors = self._map_guidance_cache.setdefault(map_key, ({}, {}))
        self.global_distance_fields = fields
        self.global_route_successors = successors
        for goal in targets:
            if goal in fields:
                continue
            field = distance_field(grid, goal)
            fields[goal] = field
            successors[goal] = route_successor_field(grid, field)
            self.global_distance_field_cache_misses += 1
            self.global_guidance_precomputed += 1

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

    def _fallback(self, obs: dict, agent: int, blocked_positions: set[tuple[int, int]]) -> int:
        obstacles = np.asarray(obs["obstacles"])
        agents = np.asarray(obs["agents"])
        radius = self.cfg.patch_radius
        goal = tuple(int(target - current) for target, current in zip(obs["target_xy"], obs.get("xy", (0, 0))))
        choices = []
        for action, delta in ACTION_TO_DELTA.items():
            x, y = radius + delta[0], radius + delta[1]
            if int(obstacles[x, y]) == 0 and (action == WAIT or int(agents[x, y]) == 0):
                destination = apply_action(self.positions[agent], action)
                if action != WAIT and destination in blocked_positions:
                    continue
                path = [self.positions[agent], destination]
                if self.reservations.conflict(agent, self.clock, path) is not None:
                    continue
                field = self.global_distance_fields.get(self.goals[agent]) if self.goals[agent] is not None else None
                if field is not None and 0 <= destination[0] < field.shape[0] and 0 <= destination[1] < field.shape[1]:
                    distance = int(field[destination])
                else:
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
                # Compatibility fallback for environments without a complete
                # target stream. Normal POGEMA evaluation prewarms all goals.
                self._precompute_guidance(grid, {goal})
                field = self.global_distance_fields[goal]
            successor = self.global_route_successors[goal]
            route = route_patch_from_successors(successor, start, self.cfg.patch_radius)
            distance = distance_patch_from_field(field, start, self.cfg.patch_radius)
            if route.shape == patch_shape and distance.shape == patch_shape:
                self.global_guidance_uses += 1
                return route, distance
        zeros = np.zeros(patch_shape, dtype=np.float32)
        return zeros, zeros

    def _candidate_input(self, obs: dict, agent: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bytes]:
        """Prepare one policy observation; policy/decode are batched later."""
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
        return patch, goal, dynamic, route, distance, patch_np.tobytes()

    def _field_progress(self, agent: int, actions: list[int]) -> float:
        """Static shortest-path progress of a complete macro in the global map.

        This is deliberately only a ranking signal.  Dynamic occupancy and the
        reservation table still decide whether a candidate can be committed.
        """
        goal = self.goals[agent]
        if goal is None or goal not in self.global_distance_fields:
            return 0.0
        field = self.global_distance_fields[goal]
        start = self.positions[agent]
        end = start
        for action in actions:
            end = apply_action(end, action)
        limit = np.iinfo(np.int32).max
        if not (0 <= end[0] < field.shape[0] and 0 <= end[1] < field.shape[1]):
            return -float(len(actions))
        start_distance, end_distance = int(field[start]), int(field[end])
        if start_distance >= limit or end_distance >= limit:
            return 0.0
        return float(start_distance - end_distance)

    def _history_batch(self, agents: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Materialize cached completed-token history for one batched policy call.

        ``record['feature']`` is the prior decision's CNN summary.  In
        particular, no historical obstacle/dynamic patch is passed through
        :meth:`TokenPolicy.encode_map` on this online path.
        """
        count = len(agents)
        length = self.policy.config.history_length
        hidden = self.policy.config.hidden_dim
        features = torch.zeros((count, length, hidden), device=self.device)
        codes = torch.zeros((count, length), device=self.device, dtype=torch.long)
        metadata = torch.zeros((count, length, 6), device=self.device)
        mask = torch.ones((count, length), device=self.device, dtype=torch.bool)
        for row, agent in enumerate(agents):
            records = list(self.histories[agent])[-length:]
            self.history_feature_cache_reads += len(records)
            first = length - len(records)
            for offset, record in enumerate(records):
                slot = first + offset
                features[row, slot] = record["feature"]
                codes[row, slot] = int(record["code"])
                metadata[row, slot] = record["metadata"]
                mask[row, slot] = False
        return features, codes, metadata, mask

    def _finalize_active_token(self, agent: int, discard: bool = False) -> None:
        active = self.active_tokens[agent]
        if active is None:
            return
        if not discard:
            planned = max(1, int(active["planned_length"]))
            executed = int(active["executed_length"])
            status = active["status"]
            # planned progress is available immediately at commitment time;
            # it is a stable proxy when a shield interrupts the macro early.
            metadata = torch.tensor(
                [
                    planned / max(1, self.tokenizer.config.max_len),
                    executed / max(1, self.tokenizer.config.max_len),
                    float(active["progress"]) / max(1, self.tokenizer.config.max_len),
                    float(status == "completed"),
                    float(status == "interrupted"),
                    float(status in {"fallback", "shielded"}),
                ],
                device=self.device,
            )
            self.histories[agent].append(
                {"feature": active["feature"], "code": active["code"], "metadata": metadata}
            )
            self.history_feature_cache_writes += 1
        self.active_tokens[agent] = None

    @torch.no_grad()
    def _candidates_batch(
        self, observations: list[dict], agents: list[int]
    ) -> tuple[dict[int, list[tuple[int, list[int]]]], dict[int, torch.Tensor]]:
        """Score/decode all newly idle agents in one inference batch."""
        prepared = [self._candidate_input(observations[agent], agent) for agent in agents]
        patches = torch.cat([item[0] for item in prepared], dim=0)
        goals = torch.cat([item[1] for item in prepared], dim=0)
        dynamics = torch.cat([item[2] for item in prepared], dim=0)
        routes = torch.cat([item[3] for item in prepared], dim=0)
        distances = torch.cat([item[4] for item in prepared], dim=0)
        history_features, history_codes, history_metadata, history_mask = self._history_batch(agents)
        logits, summaries = self.policy.forward_with_cached_history(
            patches,
            goals,
            dynamics,
            routes,
            distances,
            history_features,
            history_codes,
            history_metadata,
            history_mask,
            return_summary=True,
        )
        log_probs = torch.log_softmax(logits, dim=-1)
        count = min(self.cfg.top_k, logits.shape[-1])
        top_codes = logits.topk(count, dim=-1).indices
        decoded: list[list[int] | None] = [None] * (len(agents) * count)
        misses: list[int] = []
        for row, (_, _, _, _, _, patch_key) in enumerate(prepared):
            for rank, code in enumerate(top_codes[row].tolist()):
                index = row * count + rank
                cached = self._decoded_token_cache.get((patch_key, int(code)))
                if cached is None:
                    misses.append(index)
                    self.decoder_cache_misses += 1
                else:
                    decoded[index] = list(cached)
                    self.decoder_cache_hits += 1
        if misses:
            source_rows = torch.tensor([index // count for index in misses], device=self.device)
            decoded_misses = self.tokenizer.decode_codes(
                patches.index_select(0, source_rows),
                top_codes.reshape(-1)[misses],
                static_safe=bool(getattr(self.cfg, "static_safe_decode", True)),
            )
            for index, actions in zip(misses, decoded_misses):
                row = index // count
                code = int(top_codes.reshape(-1)[index])
                patch_key = prepared[row][5]
                cached_actions = list(actions)
                self._decoded_token_cache[(patch_key, code)] = cached_actions
                decoded[index] = cached_actions
        output: dict[int, list[tuple[int, list[int]]]] = {}
        for row, agent in enumerate(agents):
            candidates = []
            for rank, code in enumerate(top_codes[row].tolist()):
                actions = decoded[row * count + rank]
                assert actions is not None
                progress = self._field_progress(agent, actions)
                score = (
                    float(log_probs[row, code])
                    + self.cfg.length_bonus * max(len(actions) - 1, 0)
                    + self.cfg.field_progress_weight * max(progress, 0.0)
                    + self.cfg.field_regression_penalty * min(progress, 0.0)
                )
                candidates.append((score, int(code), actions))
            candidates.sort(reverse=True, key=lambda item: item[0])
            output[agent] = [(code, actions) for _, code, actions in candidates]
        return output, {agent: summaries[row].detach() for row, agent in enumerate(agents)}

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
                # Route/distance features are goal-conditioned. Old token
                # history is deliberately not reused across lifelong targets.
                self.histories[agent].clear()
                self._finalize_active_token(agent, discard=True)
            if self.queues[agent] and (observed_goal != self.goals[agent] or actual_position != predicted_position):
                self.queues[agent].clear()
                self.reservations.release(agent, self.clock + 1)
                self.interruptions += 1
                if self.active_tokens[agent] is not None:
                    self.active_tokens[agent]["status"] = "interrupted"
            self.goals[agent] = observed_goal
        # A token that consumed its final primitive action on the previous
        # environment step becomes history before the next policy query.
        for agent in range(len(observations)):
            if self.active_tokens[agent] is not None and not self.queues[agent]:
                self._finalize_active_token(agent)
        # An unplanned agent may stay put, so it blocks every future point of
        # a candidate macro.  Once an agent has committed to leave on this
        # tick, its current cell can be followed into; reservations then check
        # the actual space-time path.  This permits safe convoy movement in
        # corridors instead of conservatively serialising every agent.
        blocked_positions = set(self.positions)
        idle_agents = [agent for agent in range(len(observations)) if not self.queues[agent]]
        candidate_sets, summaries = self._candidates_batch(observations, idle_agents) if idle_agents else ({}, {})
        for agent in idle_agents:
            obs = observations[agent]
            self.decisions += 1
            chosen: list[int] | None = None
            chosen_code: int | None = None
            status = "completed"
            for code, actions in candidate_sets[agent]:
                if not actions or all(action == WAIT for action in actions):
                    self.wait_rejections += 1
                    continue
                relative_path = self._local_path(np.asarray(obs["obstacles"]), actions)
                if relative_path is None:
                    self.static_rejections += 1
                    continue
                path = [(self.positions[agent][0] + p[0], self.positions[agent][1] + p[1]) for p in relative_path]
                if any(p in blocked_positions - {self.positions[agent]} for p in path[1:]):
                    self.occupancy_rejections += 1
                    continue
                if self.reservations.conflict(agent, self.clock, path) is None:
                    chosen = actions
                    chosen_code = code
                    break
                self.reservation_rejections += 1
            if chosen is None:
                self.fallbacks += 1
                chosen = [self._fallback(obs, agent, blocked_positions)]
                chosen_code = self.policy.config.codebook_size
                status = "fallback"
            path = [self.positions[agent]]
            for action in chosen:
                path.append(apply_action(path[-1], action))
            if self.reservations.commit(agent, self.clock, path) is not None:
                chosen = [WAIT]
                chosen_code = self.policy.config.codebook_size
                status = "fallback"
                path = [self.positions[agent], self.positions[agent]]
                self.reservations.commit(agent, self.clock, path)
            self.queues[agent] = list(chosen)
            assert chosen_code is not None
            self.active_tokens[agent] = {
                "code": int(chosen_code),
                "feature": summaries[agent],
                "planned_length": len(chosen),
                "executed_length": 0,
                "progress": self._field_progress(agent, chosen),
                "status": status,
            }
            if chosen[0] != WAIT:
                blocked_positions.discard(self.positions[agent])
            self.committed_lengths.append(len(chosen))
            progress = self._field_progress(agent, chosen)
            self.committed_field_progress.append(progress)
            self.regressing_commitments += int(progress < 0)
        actions = [queue.pop(0) for queue in self.queues]
        actions, shielded = self._shield_actions(actions)
        self.shielded_agents += len(shielded)
        for agent in shielded:
            if self.queues[agent]:
                self.interruptions += 1
            self.queues[agent].clear()
            if self.active_tokens[agent] is not None:
                self.active_tokens[agent]["status"] = "shielded"
            self.reservations.release(agent, self.clock + 1)
            path = [self.positions[agent], apply_action(self.positions[agent], actions[agent])]
            self.reservations.commit(agent, self.clock, path)
        for agent in range(len(actions)):
            active = self.active_tokens[agent]
            if active is not None and agent not in shielded:
                active["executed_length"] += 1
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
            "token_guidance_precomputed": float(self.global_guidance_precomputed),
            "token_distance_field_cache_misses": float(self.global_distance_field_cache_misses),
            "token_mean_committed_field_progress": float(np.mean(self.committed_field_progress)) if self.committed_field_progress else 0.0,
            "token_regressing_commitments": float(self.regressing_commitments),
            "token_decoder_cache_hits": float(self.decoder_cache_hits),
            "token_decoder_cache_misses": float(self.decoder_cache_misses),
            "token_history_feature_cache_reads": float(self.history_feature_cache_reads),
            "token_history_feature_cache_writes": float(self.history_feature_cache_writes),
            "token_history_feature_cache_size": float(sum(len(history) for history in self.histories)),
        }


def register_with_toolbox() -> None:
    """Register Token-LMAPF beside RHCR/LaCAM/Follower in ToolboxRegistry."""
    if Extra is None:
        raise ImportError("Install the 'pogema' extra before registering Token-LMAPF")
    from pogema_toolbox.registry import ToolboxRegistry
    ToolboxRegistry.register_algorithm("TokenLMAPF", TokenLMAPFInference, TokenLMAPFConfig)
