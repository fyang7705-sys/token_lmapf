from __future__ import annotations

from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch

from .constants import ACTION_TO_DELTA, WAIT, apply_action
from .coordination import ActiveToken, AgentExecutionState, CandidateToken, PlanningTransaction
from .dynamic_models import load_dynamic_policy, load_dynamic_tokenizer
from .geometry import distance_field, distance_patch_from_field, mark_target_patch
from .reservation import Conflict, ReservationTable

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
        # Match runs/pogema_rhcr_20260812_211310: newly idle agents receive
        # top-1 policy tokens only at five-tick issue boundaries.
        plan_interval: int = 5
        inference_threads: int = 1
        device: str = "auto"
        # Post-commit policy interruption is DISABLED by default. The SFT
        # interrupt head is trained to predict "first action == WAIT", and
        # PPO/CTDE training never optimizes it, so interrupting committed
        # tokens online makes deployment diverge from the RL training
        # semantics (tokens run until the safety executor intervenes).
        # Set < 1.0 (e.g. 0.5) to re-enable the legacy behavior.
        interrupt_threshold: float = 2.0
        interrupt_min_ticks: int = 1
        # Experiment knob: cap committed token length (steps). 0 = never issue
        # tokens (pure one-step PIBT fill), N = commit at most N steps of a
        # token then fill until the next boundary. None keeps the policy's
        # full committed length.
        token_commit_cap: int | None = None
        # Experiment knob: PIBT fill ranks moves by static field progress
        # minus ``fill_congestion_weight`` times the destination's dynamic
        # congestion (occupied 4-neighbors of the destination cell, current
        # tick). 0.0 keeps the legacy static ranking. Mirrors Follower's
        # dynamic cost: routes around dense cells without a re-planner.
        fill_congestion_weight: float = 0.0
        # Only a full policy token at least this long (committed actions)
        # re-issues immediately off the shared boundary after finishing
        # naturally; shorter natural finishes fall back to PIBT fill. 0 keeps
        # the unconditional re-issue. Since the learned policy tokens average
        # ~1.2 ticks, a threshold of 2+ is the interesting range.
        natural_reissue_min_length: int = 0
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
        self.tokenizer = load_dynamic_tokenizer(str(Path(cfg.tokenizer_path).resolve()), self.device)
        self.policy = load_dynamic_policy(str(Path(cfg.policy_path).resolve()), self.device)
        # One physical CNN-GRU is authoritative online. The decoder reads
        # the policy state and the same spatial backbone.
        self.tokenizer.shared_context = self.policy.shared_context
        # Persist static-map guidance across episode resets. The controller is
        # reused by native POGEMA evaluation, while the byte key prevents
        # fields from one map ever being applied to another.
        self._map_guidance_cache: dict[tuple[tuple[int, int], bytes], dict[tuple[int, int], np.ndarray]] = {}
        self.reset_states()

    def reset_states(self) -> None:
        self.states: list[AgentExecutionState] = []
        self.origins: list[tuple[int, int]] = []
        self.target_streams: list[list[tuple[int, int]]] = []
        self.reservations = ReservationTable()
        self.clock = 0
        self.decisions = 0
        self.interruptions = 0
        self.policy_token_lengths: list[int] = []
        self.position_mismatches = 0
        self.goal_changes = 0
        self.static_rejections = 0
        self.reservation_rejections = 0
        self.vertex_conflicts = 0
        self.edge_conflicts = 0
        self.pibt_resolutions = 0
        self.pibt_agents = 0
        self.pibt_failures = 0
        self.transaction_commits = 0
        self.policy_token_commits = 0
        self.prefix_token_commits = 0
        self.prefix_token_lengths: list[int] = []
        self.wait_steps = 0
        self.pibt_steps = 0
        self.async_fallbacks = 0
        self.interval_pibt_steps = 0
        self.local_recovery_sizes: list[int] = []
        self.inference_batch_sizes: list[int] = []
        self.policy_batches = 0
        self.global_guidance_uses = 0
        self.global_distance_fields: dict[tuple[int, int], np.ndarray] = {}
        self._global_grid: np.ndarray | None = None
        self._goal_to_index: dict[tuple[int, int], int] = {}
        self._guidance_stack: np.ndarray | None = None
        self.global_distance_field_cache_misses = 0
        self.global_guidance_precomputed = 0
        self.guidance_precompute_runtime = 0.0
        self.initialization_runtime = 0.0
        self.failure_log: list[dict] = []
        self._prepared_for_first_act = False
        self.full_policy_token_completions = 0
        self.policy_token_executed_lengths: list[int] = []
        self.soft_collision_action_reverts = 0
        self.policy_inference_runtime = 0.0
        self.decoder_runtime = 0.0
        self.pibt_runtime = 0.0
        self.last_policy_agents: list[int] = []
        self.recurrent_hidden: torch.Tensor | None = None
        self._dynamic_frame: dict | None = None
        self._priority_order: list[int] = []
        # Tokens re-issued off the shared plan boundary after a full
        # (non-truncated) policy token finished naturally.
        self.off_boundary_reissues = 0

    def after_reset(self) -> None:
        pass

    def after_step(self, dones) -> None:
        pass

    def record_action_reverts(self, intended: list[int], applied: list[int]) -> None:
        """Record unexpected environment reverts; safety is handled pre-step."""
        self.soft_collision_action_reverts += sum(
            int(proposed != executed) for proposed, executed in zip(intended, applied)
        )

    def prepare(self, observations: list[dict]) -> None:
        """Initialize one episode before online runtime measurement starts."""
        self.reset_states()
        start = time.perf_counter()
        self._initialize(observations)
        self.initialization_runtime = time.perf_counter() - start
        self._prepared_for_first_act = True

    def _initialize(self, observations: list[dict]) -> None:
        self.states = []
        self.target_streams = []
        self.origins = []
        for obs in observations:
            if {"global_xy", "global_target_xy"}.issubset(obs):
                # The benchmark wrapper supplies the authoritative global
                # frame used by token paths and distance guidance.
                position = tuple(int(v) for v in obs["global_xy"])
                goal = tuple(int(v) for v in obs["global_target_xy"])
                self.origins.append((0, 0))
                self.states.append(AgentExecutionState(position, position, goal, self.clock))
                stream = [tuple(int(v) for v in target) for target in obs.get("global_lifelong_targets_xy", [goal])]
                self.target_streams.append(stream or [goal])
                continue
            relative_goal = tuple(int(v) for v in obs["target_xy"])
            relative_position = tuple(int(v) for v in obs.get("xy", (0, 0)))
            if "global_lifelong_targets_xy" in obs:
                stream = [tuple(int(v) for v in goal) for goal in obs["global_lifelong_targets_xy"]]
                first_goal = stream[0]
                origin = (first_goal[0] - relative_goal[0], first_goal[1] - relative_goal[1])
                self.origins.append(origin)
                position = (origin[0] + relative_position[0], origin[1] + relative_position[1])
                self.states.append(AgentExecutionState(position, position, first_goal, self.clock))
                self.target_streams.append(stream)
            else:
                # POMAPF observations are agent-centered. A unique translated
                # frame is sufficient when global coordinates are unavailable.
                origin = (len(self.states) * 10_000, 0)
                self.origins.append(origin)
                position = (origin[0] + relative_position[0], origin[1] + relative_position[1])
                goal = (origin[0] + relative_goal[0], origin[1] + relative_goal[1])
                self.states.append(AgentExecutionState(position, position, goal, self.clock))
                self.target_streams.append([])
        # Keep future-target guidance precomputed, but expose this as a
        # separate initialization phase rather than charging it to online
        # decision runtime.
        for obs in observations:
            if "global_obstacles" not in obs:
                continue
            grid = np.asarray(obs["global_obstacles"], dtype=np.uint8)
            self._global_grid = grid
            targets = {goal for stream in self.target_streams for goal in stream}
            if "global_target_xy" in obs:
                targets.add(tuple(int(v) for v in obs["global_target_xy"]))
            self._precompute_guidance(grid, targets)
            break

    def _precompute_guidance(self, grid: np.ndarray, targets: set[tuple[int, int]]) -> None:
        start = time.perf_counter()
        map_key = (tuple(int(value) for value in grid.shape), grid.tobytes())
        fields = self._map_guidance_cache.setdefault(map_key, {})
        self.global_distance_fields = fields
        for goal in targets:
            if goal in fields:
                continue
            field = distance_field(grid, goal)
            fields[goal] = field
            self.global_distance_field_cache_misses += 1
            self.global_guidance_precomputed += 1
        # Whole-batch view used by _batch_distance_channel: one int32 stack of
        # all per-goal fields plus a goal -> row map, rebuilt whenever a field
        # is added (init and the rare on-demand fallback path).
        goal_keys = sorted(fields)
        self._goal_to_index = {goal: index for index, goal in enumerate(goal_keys)}
        self._guidance_stack = np.stack([fields[goal] for goal in goal_keys]) if goal_keys else None
        self.guidance_precompute_runtime += time.perf_counter() - start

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

    def _absolute_path(self, obs: dict, start: tuple[int, int], actions: tuple[int, ...]) -> list[tuple[int, int]] | None:
        """Expand a variable-length token and reject the first statically illegal atom."""
        safe_actions, path = self._safe_prefix_path(obs, start, actions)
        return path if len(safe_actions) == len(actions) else None

    def _safe_prefix_path(
        self,
        obs: dict,
        start: tuple[int, int],
        actions: tuple[int, ...],
    ) -> tuple[tuple[int, ...], list[tuple[int, int]]]:
        """Return the longest non-empty-or-empty statically legal prefix."""
        global_grid = np.asarray(obs["global_obstacles"]) if "global_obstacles" in obs else None
        local_grid = np.asarray(obs["obstacles"])
        radius = self.cfg.patch_radius
        path = [start]
        safe: list[int] = []
        for action in actions:
            if action not in ACTION_TO_DELTA:
                break
            destination = apply_action(path[-1], action)
            delta = (destination[0] - path[-1][0], destination[1] - path[-1][1])
            if abs(delta[0]) + abs(delta[1]) > 1:
                break
            if global_grid is not None:
                if not (
                    0 <= destination[0] < global_grid.shape[0]
                    and 0 <= destination[1] < global_grid.shape[1]
                    and int(global_grid[destination]) == 0
                ):
                    break
            else:
                x = destination[0] - start[0] + radius
                y = destination[1] - start[1] + radius
                if not (0 <= x < local_grid.shape[0] and 0 <= y < local_grid.shape[1] and int(local_grid[x, y]) == 0):
                    break
            safe.append(action)
            path.append(destination)
        return tuple(safe), path

    def _distance_channel(self, obs: dict, patch_shape: tuple[int, int]) -> np.ndarray:
        """Project the precomputed global cost-to-go field into local FOV."""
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
            distance = distance_patch_from_field(field, start, self.cfg.patch_radius)
            if distance.shape == patch_shape:
                self.global_guidance_uses += 1
                return distance
        return np.zeros(patch_shape, dtype=np.float32)

    def _observation_arrays(
        self,
        obs: dict,
        agent: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build the four observation fields shared by all policy variants."""
        patch_np = np.asarray(obs["obstacles"], dtype=np.float32)
        # Mark an in-view goal in the model-facing static channel.  Keep the
        # original observation/global map untouched for legality and distance
        # computations; -1 is a free-cell sentinel understood by the model.
        state = self.states[agent]
        patch_np = mark_target_patch(patch_np, state.position, state.goal, radius=self.cfg.patch_radius)
        agents_np = np.asarray(obs["agents"], dtype=np.float32).copy()
        radius = self.cfg.patch_radius
        agents_np[radius, radius] = 0.0
        distance_np = self._distance_channel(obs, patch_np.shape)
        relative_goal = (state.goal[0] - state.position[0], state.goal[1] - state.position[1])
        goal = np.clip(np.asarray(
            [relative_goal[0] / patch_np.shape[0], relative_goal[1] / patch_np.shape[1]],
            dtype=np.float32,
        ), -2, 2)
        return patch_np, agents_np, distance_np, goal

    def _field_progress(self, agent: int, actions: list[int]) -> float:
        """Static shortest-path progress of a complete macro in the global map.

        This is deliberately only a ranking signal. Dynamic occupancy proposes
        the route; reservation/PIBT decides whether each atom executes safely.
        """
        goal = self.states[agent].goal
        if goal not in self.global_distance_fields:
            return 0.0
        field = self.global_distance_fields[goal]
        start = self.states[agent].position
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

    def _finalize_active_token(
        self,
        agent: int,
        active: ActiveToken | None = None,
        status: str = "completed",
    ) -> None:
        state = self.states[agent]
        active = active if active is not None else state.active
        if active is None:
            return
        if active.source == "policy" and status == "completed":
            self.full_policy_token_completions += 1
            self.policy_token_executed_lengths.append(int(active.cursor))
        if state.active is active:
            state.active = None

    @torch.inference_mode()
    def _candidates_batch(
        self,
        observations: list[dict],
        agents: list[int],
    ) -> dict[int, list[CandidateToken]]:
        """Score/decode all newly idle agents in one inference batch."""
        del observations
        return self._dynamic_candidates(agents)

    def _batch_observation_arrays(
        self, observations: list[dict],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batch every agent's observation fields into one set of numpy arrays.

        Semantically identical to per-agent ``_observation_arrays`` (FOV
        obstacle patch with the in-view goal sentinel, ego-zeros dynamics
        channel, per-goal cost-to-go deltas, normalized relative goal) but
        built with a handful of whole-batch operations instead of one Python
        loop per agent per tick.
        """
        radius = self.cfg.patch_radius
        size = 2 * radius + 1
        count = len(observations)
        positions = np.asarray([state.position for state in self.states], dtype=np.int64).reshape(count, 2)
        goals = np.asarray([state.goal for state in self.states], dtype=np.int64).reshape(count, 2)

        patches = np.asarray([obs["obstacles"] for obs in observations], dtype=np.float32)
        local_goal = goals - positions + radius
        visible = (
            (local_goal[:, 0] >= 0) & (local_goal[:, 0] < size)
            & (local_goal[:, 1] >= 0) & (local_goal[:, 1] < size)
        )
        rows = np.flatnonzero(visible)
        patches[rows, local_goal[rows, 0], local_goal[rows, 1]] = -1.0

        dynamics = np.asarray([obs["agents"] for obs in observations], dtype=np.float32)
        dynamics[:, radius, radius] = 0.0

        distances = self._batch_distance_channel(positions, goals, radius, size)

        relative = goals - positions
        goal_np = np.clip(relative.astype(np.float32) / size, -2, 2)
        return patches, dynamics, distances, goal_np

    def _batch_distance_channel(
        self, positions: np.ndarray, goals: np.ndarray, radius: int, size: int,
    ) -> np.ndarray:
        """Project the precomputed per-goal global fields into all FOVs at once."""
        if self._guidance_stack is None or self._global_grid is None:
            # Environments without the global guidance wrapper never produce
            # guidance; the legacy per-agent path returns zeros for them too.
            return np.zeros((len(positions), size, size), dtype=np.float32)
        fields = self.global_distance_fields
        missing = {tuple(goal) for goal in goals} - set(fields)
        if missing:
            self._precompute_guidance(self._global_grid, missing)
            fields = self.global_distance_fields
        index = self._goal_to_index
        goal_idx = np.fromiter(
            (index[tuple(goal)] for goal in goals), dtype=np.int64, count=len(goals),
        )
        stack = self._guidance_stack
        assert stack is not None
        limit = np.iinfo(np.int32).max
        offsets = np.arange(-radius, radius + 1, dtype=np.int64)
        yy = positions[:, 0][:, None, None] + offsets[None, :, None]  # (N, H, 1)
        xx = positions[:, 1][:, None, None] + offsets[None, None, :]  # (N, 1, W)
        height, width = stack.shape[1], stack.shape[2]
        in_patch = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
        windows = stack[
            goal_idx[:, None, None],
            np.clip(yy, 0, height - 1),
            np.clip(xx, 0, width - 1),
        ]
        windows = np.where(in_patch, windows, limit)
        current = stack[goal_idx, positions[:, 0], positions[:, 1]]
        guidance = np.ones((len(positions), size, size), dtype=np.float32)
        cells = (windows < limit) & (current < limit)[:, None, None]
        if np.any(cells):
            clip = 20
            guidance[cells] = np.clip(
                windows[cells].astype(np.int64) - np.broadcast_to(
                    current[:, None, None], windows.shape,
                )[cells].astype(np.int64),
                -clip, clip,
            ).astype(np.float32) / float(clip)
        self.global_guidance_uses += len(positions)
        return guidance

    @torch.inference_mode()
    def _advance_dynamic_context(self, observations: list[dict]) -> None:
        """Advance every agent's GRU once per environment tick in one batch."""
        patches, dynamics, distances, goals = self._batch_observation_arrays(observations)
        patches = torch.from_numpy(patches[:, None]).to(self.device)
        dynamics = torch.from_numpy(dynamics[:, None]).to(self.device)
        distances = torch.from_numpy(distances[:, None]).to(self.device)
        goals = torch.from_numpy(goals).to(self.device)
        start = time.perf_counter()
        logits, state, interrupt = self.policy(
            patches, goals, dynamics, distances, hidden=self.recurrent_hidden, return_state=True
        )
        self.policy_inference_runtime += time.perf_counter() - start
        self.recurrent_hidden = state.detach()
        self._dynamic_frame = {
            "patches": patches, "dynamics": dynamics, "distances": distances,
            "logits": logits, "state": state, "interrupt": interrupt,
        }
        self.policy_batches += 1

    @torch.inference_mode()
    def _dynamic_candidates(self, agents: list[int]):
        if self._dynamic_frame is None:
            raise RuntimeError("dynamic recurrent frame was not advanced")
        frame = self._dynamic_frame
        rows = torch.tensor(agents, device=self.device, dtype=torch.long)
        logits = frame["logits"].index_select(0, rows)
        states = frame["state"].index_select(0, rows)
        top_codes = logits.argmax(-1)
        start = time.perf_counter()
        decoded = self.tokenizer.decode_codes(
            frame["patches"].index_select(0, rows), frame["distances"].index_select(0, rows), top_codes,
            static_safe=False, dynamic=frame["dynamics"].index_select(0, rows), recurrent_context=states,
        )
        self.decoder_runtime += time.perf_counter() - start
        output = {
            agent: [CandidateToken(int(top_codes[row]), tuple(decoded[row]))]
            for row, agent in enumerate(agents)
        }
        return output

    def _priority(self, agent: int) -> tuple[int, int]:
        return self.clock - self.states[agent].task_start_time, -agent

    def _is_plan_boundary(self) -> bool:
        return self.clock % max(1, self.cfg.plan_interval) == 0

    def _record_conflicts(self, conflicts: list[Conflict]) -> None:
        self.reservation_rejections += int(bool(conflicts))
        self.vertex_conflicts += sum(conflict.kind == "vertex" for conflict in conflicts)
        self.edge_conflicts += sum(conflict.kind == "edge_swap" for conflict in conflicts)

    def _pibt_actions(self, agent: int, preferred: tuple[int, ...] = ()) -> list[int]:
        ordered = list(dict.fromkeys(
            action for action in preferred if action in ACTION_TO_DELTA and action != WAIT
        ))
        moves = [action for action in ACTION_TO_DELTA if action != WAIT and action not in ordered]
        weight = float(self.cfg.fill_congestion_weight)
        if weight > 0.0:
            moves.sort(key=lambda action: (
                -(self._field_progress(agent, [action]) - weight * self._congestion(agent, action)), action))
        else:
            moves.sort(key=lambda action: (-self._field_progress(agent, [action]), action))
        return ordered + moves + [WAIT]

    def _congestion(self, agent: int, action: int) -> float:
        """Dynamic congestion at the destination cell: double weight for the
        cell itself being occupied (Follower's num_occupations semantics —
        its A* adds the destination's occupancy count to the edge cost) plus
        one per occupied 4-neighbor, excluding the agent's own cell."""
        end = apply_action(self.states[agent].position, action)
        occ = getattr(self, "_occupancy", {})
        score = 2.0 * float(occ.get(end, 0))
        x, y = end
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if occ.get((x + dx, y + dy), 0):
                score += 1.0
        if occ.get(self.states[agent].position, 0):
            score -= 1.0
        return score

    def _pibt_active(self, agent: int, action: int, observations: list[dict]) -> ActiveToken | None:
        source = "wait" if action == WAIT else "pibt"
        candidate = CandidateToken(
            self.policy.config.codebook_size, (action,), source
        )
        # Inline the single-step case of _safe_prefix_path: PIBT candidates are
        # always one action, so skip the general path machinery in the hot loop.
        start = self.states[agent].position
        destination = apply_action(start, action)
        grid = observations[agent].get("global_obstacles")
        if grid is None:
            local_grid = np.asarray(observations[agent]["obstacles"])
            radius = self.cfg.patch_radius
            x = destination[0] - start[0] + radius
            y = destination[1] - start[1] + radius
            legal = (
                0 <= x < local_grid.shape[0] and 0 <= y < local_grid.shape[1]
                and int(local_grid[x, y]) == 0
            )
        else:
            legal = (
                0 <= destination[0] < grid.shape[0]
                and 0 <= destination[1] < grid.shape[1]
                and int(grid[destination]) == 0
            )
        if not legal:
            self.static_rejections += 1
            return None
        return self._active_from_candidate(agent, candidate, [start, destination])

    def _run_local_pibt(
        self,
        root: int,
        preferred: tuple[int, ...],
        observations: list[dict],
        transaction: PlanningTransaction,
    ) -> bool:
        """Resolve one atomic conflict component by priority inheritance."""
        start = time.perf_counter()
        marker = transaction.marker()
        root_priority = self._priority(root)
        participants: set[int] = set()
        assigned: set[int] = set()
        visiting: set[int] = set()

        def restore(choice_marker: int, old_participants: set[int], old_assigned: set[int]) -> None:
            transaction.rollback(choice_marker)
            participants.clear()
            participants.update(old_participants)
            assigned.clear()
            assigned.update(old_assigned)

        def assign(agent: int, choices: tuple[int, ...] = ()) -> bool:
            if agent in assigned:
                return True
            if agent in visiting:
                return False
            visiting.add(agent)
            if agent not in participants:
                participants.add(agent)
                transaction.stage_unplanned(agent, self.clock, "pibt")
            for action in self._pibt_actions(agent, choices):
                choice_marker = transaction.marker()
                old_participants, old_assigned = set(participants), set(assigned)
                active = self._pibt_active(agent, action, observations)
                if active is None:
                    continue
                conflicts = transaction.table.conflicts(agent, self.clock, list(active.path))
                owners = {conflict.other_agent for conflict in conflicts}
                if any(owner in visiting or self._priority(owner) >= root_priority for owner in owners):
                    continue
                if all(assign(owner) for owner in sorted(owners, key=self._priority, reverse=True)):
                    conflicts = transaction.table.conflicts(agent, self.clock, list(active.path))
                    if not conflicts and transaction.stage_plan(agent, self.clock, active, "pibt"):
                        assigned.add(agent)
                        visiting.remove(agent)
                        return True
                restore(choice_marker, old_participants, old_assigned)
            visiting.remove(agent)
            return False

        if assign(root, preferred):
            self.pibt_resolutions += 1
            self.pibt_agents += len(participants)
            self.local_recovery_sizes.append(len(participants))
            self.pibt_runtime += time.perf_counter() - start
            return True
        transaction.rollback(marker)
        self.pibt_failures += 1
        self.pibt_runtime += time.perf_counter() - start
        return False

    def _stage_component_wait(
        self, root: int, observations: list[dict], transaction: PlanningTransaction
    ) -> bool:
        marker = transaction.marker()
        component: set[int] = set()
        pending = [root]
        while pending:
            agent = pending.pop()
            if agent in component:
                continue
            state = self.states[agent]
            conflicts = transaction.table.hold_conflicts(agent, self.clock, state.position)
            component.add(agent)
            transaction.stage_unplanned(agent, self.clock, "component_wait")
            pending.extend(c.other_agent for c in conflicts if c.other_agent not in component)
        for agent in sorted(component):
            active = self._pibt_active(agent, WAIT, observations)
            if active is None or not transaction.stage_plan(agent, self.clock, active, "component_wait"):
                transaction.rollback(marker)
                return False
        self.local_recovery_sizes.append(len(component))
        return True

    def _commit_transaction(self, transaction: PlanningTransaction) -> None:
        for agent, active in transaction.plans.items():
            state = self.states[agent]
            previous = state.active
            if previous is not None and previous is not active:
                self._finalize_active_token(agent, previous, status="interrupted")
                self.interruptions += 1
            state.active = active
            if active is None:
                continue
            if active.source == "pibt":
                self.pibt_steps += 1
            elif active.source == "wait":
                self.wait_steps += 1
        transaction.commit()
        self.transaction_commits += 1

    def _reset_recurrent_agents(self, agents: list[int]) -> None:
        """Reset selected GRU rows without mutating an inference tensor in place."""
        if self.recurrent_hidden is None or not agents:
            return
        # _advance_dynamic_context runs under torch.inference_mode(), so the
        # stored state is an inference tensor. Cloning outside that context
        # produces a normal tensor whose selected rows may safely be reset.
        hidden = self.recurrent_hidden.clone()
        rows = torch.as_tensor(agents, dtype=torch.long, device=hidden.device)
        hidden.index_fill_(0, rows, 0)
        self.recurrent_hidden = hidden

    def _act_async_top1_pibt(self, observations, rewards=None) -> list[int]:
        """Persistent top-1 tokens with single-tick reservation and PIBT safety."""
        self.reservations = ReservationTable()
        self.last_policy_agents = []
        # Per-tick dynamic occupancy for the congestion-aware fill ranking.
        self._occupancy = {}
        for state in self.states:
            key = (int(state.position[0]), int(state.position[1]))
            self._occupancy[key] = self._occupancy.get(key, 0) + 1
        issue_boundary = self._is_plan_boundary()
        fallback: set[int] = set()
        idle: list[int] = []
        recurrent_resets: list[int] = []
        # Agents whose token finished naturally (full, non-truncated policy
        # token executed to its end). They re-issue a token immediately
        # instead of falling back to PIBT fill.
        natural_finishes: set[int] = set()
        order_dirty = False
        for agent, obs in enumerate(observations):
            state = self.states[agent]
            actual_position, observed_goal = self._synchronize(agent, obs)
            mismatch = actual_position != state.planned_position
            reward = 0.0 if rewards is None else float(rewards[agent])
            new_task = observed_goal != state.goal or reward > 0
            state.position = state.planned_position = actual_position
            if mismatch or new_task:
                self.position_mismatches += int(mismatch)
                self.goal_changes += int(new_task)
                if new_task:
                    state.goal, state.task_start_time = observed_goal, self.clock
                    order_dirty = True
                    recurrent_resets.append(agent)
                self._finalize_active_token(agent, status="interrupted")
                fallback.add(agent)
                self.async_fallbacks += 1
                continue
            state.goal = observed_goal
            active = state.active
            if active is not None and active.finished:
                # Only a full, non-truncated policy token earns an immediate
                # re-issue; a truncated (prefix) token ends in PIBT fill, as
                # its execution already failed the safety check once. An
                # optional minimum committed length guards against the short
                # learned tokens degenerating into per-tick re-decisions.
                min_natural = max(1, self.cfg.natural_reissue_min_length)
                natural = active.source == "policy" and len(active.actions) >= min_natural
                self._finalize_active_token(agent, status="completed")
                active = None
                if natural:
                    natural_finishes.add(agent)
            if active is None:
                idle.append(agent)
            else:
                action = active.next_action
                if action is None or self._absolute_path(obs, state.position, (action,)) is None:
                    self._finalize_active_token(agent, status="interrupted")
                    self.interruptions += 1
                    self.async_fallbacks += 1
                    fallback.add(agent)

        # Priority order (clock - task_start_time, -agent) is invariant across
        # ticks unless a task_start_time changes, so cache the full ordering
        # and recompute only on goal changes or agent-count changes.
        if order_dirty or len(self._priority_order) != len(self.states):
            self._priority_order = sorted(range(len(self.states)), key=self._priority, reverse=True)

        self._reset_recurrent_agents(recurrent_resets)

        self._advance_dynamic_context(observations)
        assert self._dynamic_frame is not None
        for agent, state in enumerate(self.states):
            if state.active is not None and state.active.cursor >= self.cfg.interrupt_min_ticks and float(
                torch.sigmoid(self._dynamic_frame["interrupt"][agent])
            ) > self.cfg.interrupt_threshold:
                self._finalize_active_token(agent, status="interrupted")
                self.interruptions += 1
                fallback.add(agent)
                if agent not in idle:
                    idle.append(agent)

        cap = self.cfg.token_commit_cap
        # Tokens are normally issued on the shared plan boundary; additionally,
        # an agent whose full policy token finished naturally re-issues one
        # immediately instead of falling back to PIBT fill (truncated tokens
        # and interruptions still fall back, since those executions already
        # failed their safety check once).
        plan_roots = (
            []
            if cap == 0
            else [agent for agent in idle if agent not in fallback
                  and (issue_boundary or agent in natural_finishes)]
        )
        if plan_roots:
            candidates = self._candidates_batch(observations, sorted(plan_roots))
            self.decisions += len(plan_roots)
            self.inference_batch_sizes.append(len(plan_roots))
            self.last_policy_agents = list(plan_roots)
            for agent in plan_roots:
                candidate = candidates[agent][0] if candidates.get(agent) else None
                if candidate is None:
                    fallback.add(agent)
                    self.async_fallbacks += 1
                    continue
                safe_actions, path = self._safe_prefix_path(
                    observations[agent], self.states[agent].position, candidate.actions
                )
                if not safe_actions:
                    self.static_rejections += 1
                    fallback.add(agent)
                    self.async_fallbacks += 1
                    continue
                if cap is not None:
                    # Experiment: commit at most ``cap`` steps, then one-step
                    # PIBT fills carry the agent until the next boundary.
                    safe_actions = safe_actions[:cap]
                truncated = len(safe_actions) < len(candidate.actions)
                committed = CandidateToken(
                    candidate.code,
                    safe_actions,
                    "prefix" if truncated else "policy",
                )
                self.states[agent].active = self._active_from_candidate(
                    agent, committed, path
                )
                if truncated:
                    self.prefix_token_commits += 1
                    self.prefix_token_lengths.append(len(safe_actions))
                else:
                    self.policy_token_commits += 1
                    self.policy_token_lengths.append(len(safe_actions))
                if not issue_boundary:
                    self.off_boundary_reissues += 1

        # Agents whose token ended by truncation (a safe-prefix commit, an
        # interruption, or a rejected plan) have no active token and are kept
        # moving by one-step PIBT fill. Full policy tokens that finished
        # naturally were re-issued above and already hold an active token, so
        # they do not reach this fallback.
        fallback.update(
            agent for agent, state in enumerate(self.states)
            if state.active is None
        )
        for agent in self._priority_order:
            if agent in fallback:
                continue
            state = self.states[agent]
            action = None if state.active is None else state.active.next_action
            if action is None:
                continue
            conflicts = self.reservations.replace_plan(
                agent, self.clock, [state.position, apply_action(state.position, action)]
            )
            if conflicts:
                self._record_conflicts(conflicts)
                self._finalize_active_token(agent, status="interrupted")
                self.interruptions += 1
                self.async_fallbacks += 1
                fallback.add(agent)

        transaction = PlanningTransaction(self.reservations)
        for agent in (candidate for candidate in self._priority_order if candidate in fallback):
            # A higher-priority root may already have assigned this agent
            # while resolving its inherited-priority component.
            if transaction.plans.get(agent) is not None:
                continue
            self.interval_pibt_steps += 1
            if not self._run_local_pibt(agent, (), observations, transaction):
                if not self._stage_component_wait(agent, observations, transaction):
                    raise RuntimeError("async PIBT fallback has no collision-free WAIT transaction")
        if transaction.plans:
            self._commit_transaction(transaction)
        else:
            transaction.commit()

        actions: list[int] = []
        for state in self.states:
            active = state.active
            if active is None or active.next_action is None:
                actions.append(WAIT)
                state.planned_position = state.position
                continue
            action = active.next_action
            actions.append(action)
            state.planned_position = apply_action(state.position, action)
            active.cursor += 1
        self.clock += 1
        return actions

    def _active_from_candidate(
        self,
        agent: int,
        candidate: CandidateToken,
        path: list[tuple[int, int]],
    ) -> ActiveToken:
        actions = list(candidate.actions)
        return ActiveToken(
            code=candidate.code,
            actions=candidate.actions,
            path=tuple(path),
            source=candidate.source,
            progress=self._field_progress(agent, actions),
        )

    def act(self, observations, rewards=None, dones=None, info=None, skip_agents=None):
        reset_observation = bool(observations[0].get("after_reset", False))
        if not self.states or (reset_observation and not self._prepared_for_first_act):
            self.prepare(observations)
        self._prepared_for_first_act = False

        return self._act_async_top1_pibt(observations, rewards)

    def get_additional_info(self) -> dict[str, float]:
        action_commits = self.policy_token_commits + self.prefix_token_commits + self.pibt_steps + self.wait_steps
        return {
            "token_decisions": float(self.decisions),
            "token_policy_commit_count": float(self.policy_token_commits),
            "token_policy_mean_length": float(np.mean(self.policy_token_lengths)) if self.policy_token_lengths else 0.0,
            "token_prefix_commit_count": float(self.prefix_token_commits),
            "token_prefix_mean_length": float(np.mean(self.prefix_token_lengths)) if self.prefix_token_lengths else 0.0,
            "token_wait_steps": float(self.wait_steps),
            "token_wait_step_ratio": self.wait_steps / max(action_commits, 1),
            "token_full_policy_completion_rate": self.full_policy_token_completions / max(self.policy_token_commits, 1),
            "token_effective_policy_length": float(np.mean(self.policy_token_executed_lengths)) if self.policy_token_executed_lengths else 0.0,
            "token_soft_collision_action_reverts": float(self.soft_collision_action_reverts),
            "token_policy_runtime": self.policy_inference_runtime,
            "token_decoder_runtime": self.decoder_runtime,
            "token_pibt_runtime": self.pibt_runtime,
            "token_interruptions": float(self.interruptions),
            "token_position_mismatches": float(self.position_mismatches),
            "token_goal_changes": float(self.goal_changes),
            "token_static_rejections": float(self.static_rejections),
            "token_reservation_rejections": float(self.reservation_rejections),
            "token_vertex_conflicts": float(self.vertex_conflicts),
            "token_edge_conflicts": float(self.edge_conflicts),
            "token_pibt_resolutions": float(self.pibt_resolutions),
            "token_pibt_agents": float(self.pibt_agents),
            "token_pibt_failures": float(self.pibt_failures),
            "token_pibt_steps": float(self.pibt_steps),
            "token_async_fallbacks": float(self.async_fallbacks),
            "token_transaction_commits": float(self.transaction_commits),
            "token_mean_local_recovery_size": float(np.mean(self.local_recovery_sizes)) if self.local_recovery_sizes else 0.0,
            "plan_interval": float(self.cfg.plan_interval),
            "plan_interval_pibt_steps": float(self.interval_pibt_steps),
            "token_inference_batches": float(len(self.inference_batch_sizes)),
            "token_mean_inference_batch_size": float(np.mean(self.inference_batch_sizes)) if self.inference_batch_sizes else 0.0,
            "token_policy_batches": float(self.policy_batches),
            "token_global_guidance_uses": float(self.global_guidance_uses),
            "token_guidance_precomputed": float(self.global_guidance_precomputed),
            "token_initialization_runtime": self.initialization_runtime,
            "token_guidance_precompute_runtime": self.guidance_precompute_runtime,
            "token_distance_field_cache_misses": float(self.global_distance_field_cache_misses),
        }


def register_with_toolbox() -> None:
    """Register Token-LMAPF beside RHCR/LaCAM/Follower in ToolboxRegistry."""
    if Extra is None:
        raise ImportError("Install the 'pogema' extra before registering Token-LMAPF")
    from pogema_toolbox.registry import ToolboxRegistry
    ToolboxRegistry.register_algorithm("TokenLMAPF", TokenLMAPFInference, TokenLMAPFConfig)
