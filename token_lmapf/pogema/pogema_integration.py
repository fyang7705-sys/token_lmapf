from __future__ import annotations

from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch

from ..core.constants import ACTION_TO_DELTA, NUM_ACTIONS, WAIT, apply_action
from ..data.data import _boundary
from ..core.coordination import ActiveToken, AgentExecutionState, CandidateToken, PlanningTransaction
from ..models.dynamic_models import (
    PolicyRLToken, load_dynamic_policy, load_dynamic_tokenizer,
    load_online_dual, load_policy_rl_checkpoint,
)
from ..core.geometry import distance_field, distance_patch_from_field, mark_target_patch
from ..core.reservation import Conflict, ReservationTable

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
        # Online-dual system (docs/onlineML.md §8): when set, loads the
        # dual-GRU checkpoint instead of the legacy tokenizer+policy pair.
        # The system owns both GRUs, the shared CNN and the decoder; token
        # endings come from the policy-side termination head.
        system_path: str = ""
        policy_rl: bool = False
        patch_radius: int = 5
        inference_threads: int = 1
        device: str = "auto"
        # Stepwise decoding: a committed token carries only its first decoded
        # action; each subsequent tick the policy's stop head decides, from
        # the current tick's GRU state, whether the token ends here
        # (sigmoid(stop) > stop_threshold -> finalize completed and re-issue
        # immediately) or whether one more atom is decoded and appended.
        stop_threshold: float = 0.5
        # Inference legality mask (ablation, default off — measured net
        # negative on the 100% row: 0.709 vs 0.775, the decoder's second-best
        # atom is worse than the PIBT fill it replaces): statically illegal
        # atoms (bounds/obstacles) are set to -inf before argmax at decision
        # and append time. Mirrors _safe_prefix_path's static checks; dynamic
        # conflicts still go to the PIBT executor.
        decode_legality_mask: bool = False
        # If a goal is visible in the local patch, bias decoder logits toward
        # actions that reduce the precomputed distance-to-goal field.
        goal_visible_override: bool = False
        goal_visible_bias: float = 5.0
        # Ablation gate: 0 never issues policy tokens (pure one-step PIBT
        # fill). Any other value is meaningless as a commit cap now — stepwise
        # decoding commits exactly one atom per decision.
        token_commit_cap: int | None = None
        # Experiment knob: PIBT fill ranks moves by static field progress
        # minus ``fill_congestion_weight`` times the destination's dynamic
        # congestion (occupied 4-neighbors of the destination cell, current
        # tick). 0.0 keeps the legacy static ranking. Mirrors Follower's
        # dynamic cost: routes around dense cells without a re-planner.
        fill_congestion_weight: float = 0.0
        soft_collision: bool = False
        reset_recurrent_on_task: bool = False
        # Phase-2 oracle evaluation. ``code_source``:
        #   "policy"   — deterministic latent predicted by the policy
        #   "oracle"   — RHCR is re-invoked from the current real state and
        #                its expert action segment is encoded with the frozen
        #                tokenizer encoder into the code
        #   "shuffled" — the policy's top-1 codes permuted across the batch
        #                (semantics-ablation control)
        #   "random"   — an independent N(0,I) code is
        #                drawn at every token issue; policy termination and
        #                the complete decoder/executor path are unchanged.
        # ``oracle_duration`` ("segment" = 2A fixed expert-segment length,
        # "stop" = 2B frozen SFT stop head) only applies to code_source
        # "oracle". ``oracle_test_agents``: None = every agent runs the token
        # chain (100% oracle); [] = none; otherwise the listed agents run the
        # chain and every other agent executes the internal RHCR controller's
        # action (mixed environment, phase-2 spec).
        code_source: str = "policy"
        random_latent_seed: int = 7
        oracle_duration: str = "segment"
        oracle_test_agents: list[int] | None = None
        oracle_seed: int = 7
        # Soft-boundary guard of the oracle segment rule (data.event_min_len).
        oracle_min_len: int = 3
        # Shuffled-code ablation mode (code_source "shuffled"): deterministic
        # derangement g' = (g + Δg) mod G, c' = (c + Δc) mod C with Δ ≠ 0 — a
        # bijection with no fixed point, valid for any batch size (the old
        # intra-batch permutation is the identity for a single test agent).
        # "zero" blanks the code embeddings fed to the decoder; "fixed" pins
        # every agent to the same code.
        shuffle_mode: str = "both"
        shuffle_delta_geo: int = 7
        shuffle_delta_coord: int = 5
else:
    class TokenLMAPFConfig:  # pragma: no cover - documentation fallback
        pass


def _device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))


def _oracle_segment(
    actions: list[int], positions: list[tuple[int, int]],
    goal: tuple[int, int], grid: np.ndarray,
    max_len: int, event_min_len: int,
) -> int:
    """First event boundary in an RHCR action stream (same rule as data.py).

    ``positions`` are the projected future positions (start + actions);
    ``goal`` is the agent's current target, constant inside the segment.
    Returns the segment length in ticks (1..len(actions)).
    """
    targets = [goal] * (len(actions) + 1)
    for t in range(1, len(actions)):
        why = _boundary(actions, positions, targets, grid, 0, t, max_len, event_min_len)
        if why is not None:
            return t
    return len(actions)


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
        if cfg.system_path:
            # Online-dual system: the twin tokenizer is a frozen encoder-only
            # copy kept for oracle code queries; the system owns both GRUs,
            # the shared CNN and the decoder. There is no separate policy.
            if cfg.policy_rl:
                self.system, self.tokenizer = load_policy_rl_checkpoint(
                    str(Path(cfg.system_path).resolve()), self.device, deployment=True,
                )
            else:
                self.system, self.tokenizer = load_online_dual(
                    str(Path(cfg.system_path).resolve()), self.device,
                )
            self.policy = None
        else:
            self.system = None
            self.tokenizer = load_dynamic_tokenizer(str(Path(cfg.tokenizer_path).resolve()), self.device)
            self.policy = load_dynamic_policy(str(Path(cfg.policy_path).resolve()), self.device)
            # One physical CNN-GRU is authoritative online. The decoder reads
            # the policy state and the same spatial backbone.
            self.tokenizer.shared_context = self.policy.shared_context
        # Persist static-map guidance across episode resets. The controller is
        # reused by native POGEMA evaluation, while the byte key prevents
        # fields from one map ever being applied to another.
        self._map_guidance_cache: dict[tuple[tuple[int, int], bytes], dict[tuple[int, int], np.ndarray]] = {}
        self._rhcr_controller = None
        self._rhcr_action_cache: list[int] | None = None
        # Episode-persistent RHCR instance for oracle code queries. Every
        # decision re-initializes it from the live state via the injected
        # after_reset frame, so reusing the C++ controller is equivalent to
        # constructing a fresh one while skipping the per-decision construction cost.
        self._oracle_rhcr = None
        self._token_agents: set[int] | None = None
        self._random_latent_generator = torch.Generator(device=self.device)
        self.set_random_latent_seed(int(self.cfg.random_latent_seed))
        test_agents = self.cfg.oracle_test_agents
        if test_agents is not None:
            self._token_agents = set(int(agent) for agent in test_agents)
            if self._token_agents:
                from rhcr_cpp.rhcr import RHCRConfig, RHCRInference

                self._rhcr_controller = RHCRInference(RHCRConfig(
                    name="RHCR", simulation_window=5, planning_window=10,
                    time_limit=10, low_level_planner="SIPP", solver="PBS",
                ))
        self.reset_states()

    def reset_states(self) -> None:
        self.states: list[AgentExecutionState] = []
        self.origins: list[tuple[int, int]] = []
        self.target_streams: list[list[tuple[int, int]]] = []
        self.reservations = ReservationTable()
        self._oracle_target_streams = None
        self._oracle_horizon = None
        self.clock = 0
        self.decisions = 0
        self.interruptions = 0
        self.stop_reissues = 0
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
        self.wait_steps = 0
        self.pibt_steps = 0
        self.async_fallbacks = 0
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
        self.goal_visible_overrides = 0
        self.pibt_runtime = 0.0
        self.last_policy_agents: list[int] = []
        self.last_policy_metadata: dict[int, dict[str, object]] = {}
        self.recurrent_hidden: torch.Tensor | None = None
        self.oracle_recurrent_hidden: torch.Tensor | None = None
        self.oracle_calls = 0
        self.oracle_latents_generated = 0
        self.oracle_runtime = 0.0
        # Online-dual: decoder-GRU state, reset together with the policy GRU
        # (both only at episode start / task change, never at token switch).
        self.low_recurrent_hidden: torch.Tensor | None = None
        self._dynamic_frame: dict | None = None
        self._priority_order: list[int] = []
        self.shuffle_logit_deltas: list[float] = []
        self.shuffle_action_changes: list[float] = []

    def set_token_agents(self, agents: list[int] | None) -> None:
        """Swap the token-chain membership of a mixed phase-2 environment.

        Phase-2 evaluation randomizes which agent runs the token chain per
        episode (``oracle_test_agents`` config only seeds the controller, the
        per-episode identity comes from ``evaluation.oracle.randomize_test_agent``).
        The priority-order cache keys on pool size only, so membership swaps
        with an equal-size pool must invalidate it explicitly.
        """
        self._token_agents = None if agents is None else set(int(a) for a in agents)
        self._priority_order = []
        # Per-episode identity rotation also restarts RHCR episode state.
        if getattr(self, "_rhcr_controller", None) is not None and hasattr(self._rhcr_controller, "reset"):
            self._rhcr_controller.reset(None)

    def set_random_latent_seed(self, seed: int) -> None:
        """Seed episode-local policy and random-baseline latent sampling."""
        self._random_latent_generator.manual_seed(int(seed))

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
            # A finalized token's fixed-duration counter (oracle 2A) dies with
            # it; a fresh decision starts from the new candidate's length.
            state.oracle_remaining = None

    @torch.inference_mode()
    def _candidates_batch(
        self,
        observations: list[dict],
        agents: list[int],
    ) -> dict[int, list[CandidateToken]]:
        """Score/decode all newly idle agents in one inference batch."""
        return self._dynamic_candidates(observations, agents)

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
        if self.system is not None:
            # Online-dual: one shared-CNN forward, both GRUs advance. The
            # policy GRU state predicts the next latent and token
            # termination; the decoder GRU state conditions the next atom.
            if isinstance(self.system, PolicyRLToken):
                state, low_state, policy_spatial, decoder_spatial = self.system.advance_context(
                    patches, dynamics, distances,
                    self.recurrent_hidden, self.low_recurrent_hidden,
                )
                latent_dim = self.system.tokenizer_config.latent_dim
                active_latent = torch.zeros(
                    len(self.states), latent_dim, device=self.device,
                )
                age = torch.zeros(len(self.states), device=self.device)
                active_rows = []
                for agent, execution in enumerate(self.states):
                    active = execution.active
                    if active is None or active.source != "policy":
                        continue
                    active_rows.append(agent)
                    active_latent[agent] = torch.as_tensor(
                        active.code, device=self.device, dtype=state.dtype,
                    )
                    age[agent] = float(active.cursor) / float(
                        self.system.policy_rl_config.token_cap
                    )
                policy_termination = torch.full(
                    (len(self.states),), -torch.inf, device=self.device,
                )
                if active_rows:
                    rows = torch.tensor(active_rows, device=self.device, dtype=torch.long)
                    policy_termination.index_copy_(0, rows, self.system.termination_logits(
                        state.index_select(0, rows),
                        active_latent.index_select(0, rows),
                        age.index_select(0, rows),
                    ))
            else:
                policy_termination, state, low_state, policy_spatial, decoder_spatial = self.system.advance_context(
                    patches, dynamics, distances,
                    self.recurrent_hidden, self.low_recurrent_hidden,
                )
            self.policy_inference_runtime += time.perf_counter() - start
            self.recurrent_hidden = state.detach()
            self.low_recurrent_hidden = low_state.detach()
            self._dynamic_frame = {
                "patches": patches, "dynamics": dynamics, "distances": distances,
                "state": state, "low_state": low_state,
                "policy_spatial": policy_spatial, "spatial": decoder_spatial,
                "policy_termination": policy_termination,
            }
            if getattr(self.cfg, "code_source", "policy") == "oracle":
                oracle_context, oracle_spatial = self.tokenizer.shared_context(
                    patches, dynamics, distances, self.oracle_recurrent_hidden,
                )
                self.oracle_recurrent_hidden = oracle_context.detach()
                self._dynamic_frame["oracle_context"] = oracle_context
                self._dynamic_frame["oracle_spatial"] = oracle_spatial
        else:
            latent, state, stop = self.policy(
                patches, goals, dynamics, distances, hidden=self.recurrent_hidden, return_state=True
            )
            self.policy_inference_runtime += time.perf_counter() - start
            self.recurrent_hidden = state.detach()
            self._dynamic_frame = {
                "patches": patches, "dynamics": dynamics, "distances": distances,
                "latent": latent,
                "state": state, "stop": stop,
            }
            if getattr(self.cfg, "code_source", "policy") == "oracle":
                self._dynamic_frame["oracle_context"] = state
                self._dynamic_frame["oracle_spatial"] = self.tokenizer.shared_context.backbone(
                    torch.cat((patches, dynamics, distances), 1)
                )
        self.policy_batches += 1

    @torch.inference_mode()
    def _dynamic_candidates(self, observations: list[dict], agents: list[int]):
        if self._dynamic_frame is None:
            raise RuntimeError("dynamic recurrent frame was not advanced")
        frame = self._dynamic_frame
        rows = torch.tensor(agents, device=self.device, dtype=torch.long)
        if self.system is not None:
            policy_latents = self.system.issue_latent(
                frame["state"], frame["policy_spatial"], rows,
            )
        else:
            policy_latents = frame["latent"].index_select(0, rows)
        latents = policy_latents
        states = frame["state"].index_select(0, rows)
        shuffle_reference = None
        if self.cfg.code_source == "policy":
            pass
        elif self.cfg.code_source == "shuffled":
            # Continuous-latent semantics ablation. "zero" blanks the latent,
            # "fixed" pins all agents to a deterministic constant, and the
            # remaining modes flip the latent sign.
            shuffle_reference = latents.clone()
            if self.cfg.shuffle_mode == "fixed":
                latents = torch.full_like(latents, float(self.cfg.shuffle_delta_coord) * 0.1)
            elif self.cfg.shuffle_mode == "zero":
                latents = torch.zeros_like(latents)
            else:
                latents = -latents
        elif self.cfg.code_source == "random":
            # Draw only for agents that are issuing a new token. The policy
            # GRU still supplies termination, so this baseline isolates the
            # decoder's dependence on meaningful latent content.
            latents = torch.randn(
                latents.shape,
                dtype=latents.dtype,
                device=latents.device,
                generator=self._random_latent_generator,
            )
        oracle_remaining_map: dict[int, int | None] = {}
        if self.cfg.code_source == "oracle":
            plan = self._oracle_latents(observations, agents)
            for row, agent in enumerate(agents):
                latent, segment_length = plan[agent]
                latents[row] = latent.to(self.device)
                if self.cfg.oracle_duration == "segment":
                    oracle_remaining_map[agent] = segment_length
                else:
                    oracle_remaining_map[agent] = None
        elif self.cfg.code_source not in {"policy", "shuffled", "random"}:
            raise ValueError(f"unsupported code_source={self.cfg.code_source!r}")
        start = time.perf_counter()
        if self.system is not None:
            decoded = self.system.decode(
                frame["spatial"].index_select(0, rows),
                latents,
                frame["low_state"].index_select(0, rows),
            )
            termination = frame["policy_termination"].index_select(0, rows)
        else:
            decoded = self.tokenizer.decode_step(
                frame["patches"].index_select(0, rows),
                frame["distances"].index_select(0, rows),
                latents,
                dynamic=frame["dynamics"].index_select(0, rows),
                recurrent_context=states,
            )
            termination = None
        self.decoder_runtime += time.perf_counter() - start
        if shuffle_reference is not None:
            # Three-level comparison: the perturbation must change the
            # decoder's action logits (level 1) and the proposed atom
            # (level 2); throughput/reverts (level 3) come from the episode
            # metrics. If logits change but throughput does not, the PIBT
            # executor or the environment fallback is masking the code.
            if self.system is not None:
                orig_logits = self.system.decode(
                    frame["spatial"].index_select(0, rows),
                    shuffle_reference,
                    frame["low_state"].index_select(0, rows),
                )
            else:
                orig_logits = self.tokenizer.decode_step(
                    frame["patches"].index_select(0, rows),
                    frame["distances"].index_select(0, rows),
                    shuffle_reference,
                    dynamic=frame["dynamics"].index_select(0, rows),
                    recurrent_context=states,
                )
            self.shuffle_logit_deltas.append(float((decoded - orig_logits).abs().mean()))
            self.shuffle_action_changes.append(
                float((decoded.argmax(-1) != orig_logits.argmax(-1)).float().mean())
            )
        action_logits = self._decoder_action_logits(decoded, observations, agents)
        first_actions = action_logits.argmax(-1)
        action_entropy = torch.distributions.Categorical(logits=action_logits).entropy()
        if termination is None:
            termination_probability = torch.sigmoid(
                frame["stop"].index_select(0, rows)
            )
        else:
            termination_probability = torch.sigmoid(termination)
        for row, agent in enumerate(agents):
            self.last_policy_metadata[int(agent)] = {
                "latent": latents[row].detach().cpu().numpy().astype(np.float32),
                "termination_probability": float(termination_probability[row]),
                "action_entropy": float(action_entropy[row]),
            }
        return {
            agent: [
                CandidateToken(
                    latents[row].detach().cpu(), (int(first_actions[row]),),
                    oracle_remaining=oracle_remaining_map.get(agent),
                )
            ]
            for row, agent in enumerate(agents)
        }

    @torch.inference_mode()
    def _oracle_latents(
        self, observations: list[dict], agents: list[int],
    ) -> dict[int, tuple[torch.Tensor, int]]:
        """Encode RHCR's fresh plan as oracle latents for the test agents.

        Phase-2 oracle: a temporary RHCR controller is initialized from the
        current real state (forcing a new plan) and replayed forward up to
        ``max_len`` ticks. Each test agent's future action stream is cut by
        the same event boundary rule used to segment the expert training
        data, and the first segment is encoded with the frozen tokenizer
        encoder, conditioned on the decision frame's patch/distance/dynamic
        and the current GRU state (exactly the SFT encoding contract).
        Returns {agent: (latent_mean, segment_length)}.
        """
        from rhcr_cpp.rhcr import RHCRConfig, RHCRInference

        frame = self._dynamic_frame
        assert frame is not None
        max_len = self.tokenizer.config.max_len
        rhcr = self._oracle_rhcr
        if rhcr is None:
            self._oracle_rhcr = rhcr = RHCRInference(RHCRConfig(
                name="RHCR", simulation_window=5, planning_window=10,
                time_limit=10, low_level_planner="SIPP", solver="PBS",
            ))
        # The environment only marks after_reset on the first act of an
        # episode; inject it so the temporary controller re-initializes
        # from the current live state. max_episode_steps is likewise only
        # present on the first frame, but RHCR needs it to build its agent,
        # so cache it when present and re-inject it on later decisions.
        horizon = observations[0].get("max_episode_steps")
        if horizon is not None:
            self._oracle_horizon = int(horizon)
        else:
            horizon = getattr(self, "_oracle_horizon", None)
            if horizon is None:
                raise RuntimeError("RHCR oracle initialization needs max_episode_steps")
        # global_lifelong_targets_xy is also dropped after the reset frame.
        # RHCR's C++ update_goal_locations reads goal_locations[k][+1] past a
        # one-element stream, so a mid-episode re-init with only the current
        # target reads garbage and dies in heuristics.at(). Cache the full
        # stream from the reset frame and re-inject it, exactly matching the
        # tick-0 initialization the mixed-mode controller performs.
        stream_0 = observations[0].get("global_lifelong_targets_xy")
        if stream_0 is not None:
            streams = self._oracle_target_streams = [
                obs["global_lifelong_targets_xy"] for obs in observations
            ]
        else:
            streams = getattr(self, "_oracle_target_streams", None)
            if streams is None:
                streams = [[obs["global_target_xy"]] for obs in observations]
        init_observations = [
            {
                **obs, "after_reset": True, "max_episode_steps": horizon,
                "global_lifelong_targets_xy": streams[i],
            }
            for i, obs in enumerate(observations)
        ]
        oracle_start = time.perf_counter()
        first_actions = [int(action) for action in rhcr.act(init_observations)]
        steps = [first_actions]
        steps.extend(
            [int(action) for action in rhcr.act(observations)]
            for _ in range(max_len - 1)
        )
        grid = np.asarray(observations[0]["global_obstacles"], dtype=np.uint8)
        plan: dict[int, tuple[torch.Tensor, int]] = {}
        for agent in agents:
            future_actions = [steps[tick][agent] for tick in range(max_len)]
            future_positions = [tuple(self.states[agent].position)]
            for action in future_actions:
                future_positions.append(apply_action(future_positions[-1], action))
            length = _oracle_segment(
                future_actions, future_positions, self.states[agent].goal,
                grid, max_len, int(self.cfg.oracle_min_len or 3),
            )
            actions_t = torch.tensor(
                [future_actions[:length]], device=self.device, dtype=torch.long,
            )
            lengths_t = torch.tensor([length], device=self.device, dtype=torch.long)
            row = torch.tensor([agent], device=self.device, dtype=torch.long)
            context = frame.get("oracle_context")
            spatial = frame.get("oracle_spatial")
            if context is None or spatial is None:
                raise RuntimeError("RHCR latent encoding requires frozen tokenizer context and spatial features")
            # ``context`` already includes the current real frame. Calling
            # tokenizer.encode would advance that frame a second time.
            latent = self.tokenizer.intent_encoder(
                context.index_select(0, row), spatial.index_select(0, row),
                actions_t, lengths_t,
            )
            plan[agent] = (latent[0].detach().cpu(), length)
        self.oracle_calls += 1
        self.oracle_latents_generated += len(plan)
        self.oracle_runtime += time.perf_counter() - oracle_start
        return plan

    @torch.inference_mode()
    def _legal_action_logits(
        self, logits: torch.Tensor, observations: list[dict], agents: list[int]
    ) -> torch.Tensor:
        """Set statically illegal atoms (out of bounds / obstacles) to -inf.

        WAIT stays legal, so the masked argmax always yields an atom that
        passes ``_safe_prefix_path``; the decoder is forced to its best legal
        alternative instead of tripping the static-illegal fallback (PIBT).
        Only the static checks are mirrored — dynamic conflicts are still the
        executor's job. No-op when ``decode_legality_mask`` is off.
        """
        if not getattr(self.cfg, "decode_legality_mask", False):
            return logits
        masked = logits.clone()
        for row, agent in enumerate(agents):
            position = self.states[agent].position
            legal = [
                len(self._safe_prefix_path(observations[agent], position, (action,))[0]) == 1
                for action in range(NUM_ACTIONS)
            ]
            masked[row] = masked[row].masked_fill(
                ~torch.tensor(legal, device=masked.device, dtype=torch.bool), float("-inf")
            )
        return masked

    def _goal_visible_action_logits(
        self, logits: torch.Tensor, observations: list[dict], agents: list[int]
    ) -> torch.Tensor:
        if not getattr(self.cfg, "goal_visible_override", False):
            return logits
        adjusted = logits.clone()
        bias = float(getattr(self.cfg, "goal_visible_bias", 5.0))
        for row, agent in enumerate(agents):
            state = self.states[agent]
            px, py = state.position
            gx, gy = state.goal
            if max(abs(gx - px), abs(gy - py)) > self.cfg.patch_radius:
                continue
            field = self.global_distance_fields.get(state.goal)
            if field is None:
                continue
            current = float(field[px, py])
            if not np.isfinite(current):
                continue
            progress = []
            for action in range(NUM_ACTIONS):
                if len(self._safe_prefix_path(observations[agent], state.position, (action,))[0]) != 1:
                    progress.append(float("-inf"))
                    continue
                nx, ny = apply_action(state.position, action)
                next_distance = float(field[nx, ny])
                progress.append(current - next_distance if np.isfinite(next_distance) else float("-inf"))
            progress_t = torch.tensor(progress, device=adjusted.device, dtype=adjusted.dtype)
            if torch.isfinite(progress_t).any() and int(progress_t.argmax()) != int(logits[row].argmax()):
                self.goal_visible_overrides += 1
            adjusted[row] = adjusted[row] + bias * progress_t
        return adjusted

    def _decoder_action_logits(
        self, logits: torch.Tensor, observations: list[dict], agents: list[int]
    ) -> torch.Tensor:
        return self._goal_visible_action_logits(
            self._legal_action_logits(logits, observations, agents), observations, agents,
        )

    def _decode_running_steps(self, observations: list[dict], fallback: set[int]) -> None:
        """Append one decoded atom to every running policy token this tick.

        A running token has executed all of its committed atoms
        (cursor == len(actions)); its next atom is decoded now from the
        current tick's real frames and GRU state, conditioned on the token's
        own code — the online image of training's stepwise teacher forcing,
        where each decode step sees the observation frame of the tick it
        acts on. An atom that is statically illegal ends the token and hands
        the agent to PIBT fill.
        """
        frame = self._dynamic_frame
        if frame is None:
            raise RuntimeError("dynamic recurrent frame was not advanced")
        running = [
            agent for agent, state in enumerate(self.states)
            if state.active is not None and state.active.source == "policy"
            and state.active.cursor >= len(state.active.actions)
        ]
        if not running:
            return
        rows = torch.tensor(running, device=self.device, dtype=torch.long)
        latents = torch.stack(
            [self.states[agent].active.code for agent in running]
        ).to(self.device)
        start = time.perf_counter()
        if self.system is not None:
            # Online-dual: one decode step under the current frame's spatial
            # features and the decoder-GRU state. Policy termination is a
            # pre-action renewal gate handled before this method is called.
            logits = self.system.decode(
                frame["spatial"].index_select(0, rows),
                latents,
                frame["low_state"].index_select(0, rows),
            )
        else:
            logits = self.tokenizer.decode_step(
                frame["patches"].index_select(0, rows),
                frame["distances"].index_select(0, rows),
                latents,
                dynamic=frame["dynamics"].index_select(0, rows),
                recurrent_context=frame["state"].index_select(0, rows),
            )
        self.decoder_runtime += time.perf_counter() - start
        for row, (agent, action) in enumerate(zip(
            running, self._decoder_action_logits(logits, observations, running).argmax(-1).tolist()
        )):
            state = self.states[agent]
            active = state.active
            assert active is not None
            safe_actions, path = self._safe_prefix_path(observations[agent], state.position, (action,))
            if not safe_actions:
                self._finalize_active_token(agent, active, status="interrupted")
                self.interruptions += 1
                self.static_rejections += 1
                self.async_fallbacks += 1
                fallback.add(agent)
                continue
            active.actions = active.actions + (action,)
            active.path = active.path + tuple(path[1:])

    def _priority(self, agent: int) -> tuple[int, int]:
        return self.clock - self.states[agent].task_start_time, -agent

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
        latent_dim = (
            self.policy.config.latent_dim if self.policy is not None
            else self.system.policy_config.latent_dim
        )
        candidate = CandidateToken(
            torch.zeros(latent_dim), (action,), source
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
        if self.low_recurrent_hidden is not None:
            low = self.low_recurrent_hidden.clone()
            low.index_fill_(0, rows, 0)
            self.low_recurrent_hidden = low
        if self.oracle_recurrent_hidden is not None:
            oracle = self.oracle_recurrent_hidden.clone()
            oracle.index_fill_(0, rows, 0)
            self.oracle_recurrent_hidden = oracle

    @torch.inference_mode()
    def _act_async_top1_pibt(self, observations, rewards=None) -> list[int]:
        """Persistent top-1 tokens with configurable dynamic collision handling."""
        soft_collision = bool(getattr(self.cfg, "soft_collision", False))
        self.reservations = ReservationTable()
        self.last_policy_agents = []
        self.last_policy_metadata = {}
        # Per-tick dynamic occupancy for the congestion-aware fill ranking.
        self._occupancy = {}
        for state in self.states:
            key = (int(state.position[0]), int(state.position[1]))
            self._occupancy[key] = self._occupancy.get(key, 0) + 1
        fallback: set[int] = set()
        idle: list[int] = []
        recurrent_resets: list[int] = []
        order_dirty = False
        for agent, obs in enumerate(observations):
            state = self.states[agent]
            actual_position, observed_goal = self._synchronize(agent, obs)
            if getattr(self, "_token_agents", None) is not None and agent not in self._token_agents:
                # RHCR-controlled agent in a mixed phase-2 environment: its
                # position must stay current for occupancy/PIBT awareness,
                # but it never runs the token chain.
                state.position = state.planned_position = actual_position
                state.goal = observed_goal
                continue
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
                self.async_fallbacks += 1
                if isinstance(self.system, PolicyRLToken):
                    idle.append(agent)
                elif soft_collision:
                    # The previous intended action was reverted by POGEMA.
                    # Re-issue the policy token from the new real state now;
                    # there is no PIBT recovery step in this mode.
                    idle.append(agent)
                else:
                    fallback.add(agent)
                continue
            state.goal = observed_goal
            active = state.active
            if active is not None and active.finished:
                if active.source == "policy" and not active.terminate_after:
                    # A policy token with all committed atoms executed is not
                    # finished: stepwise decoding appends one atom per tick
                    # until the stop head fires (legacy mode, checked below)
                    # or the policy termination head fired on the last atom
                    # (online-dual mode, ``terminate_after`` set). Tokens
                    # without the flag stay active — this is the normal
                    # per-tick state.
                    pass
                else:
                    # The policy termination head fired on the last atom
                    # (dual mode) or the token is a one-step PIBT/wait fill:
                    # executing the final atom ends the token and makes the
                    # agent idle for a fresh decision.
                    if active.source == "policy":
                        self.policy_token_lengths.append(int(active.cursor))
                        self.stop_reissues += 1
                    self._finalize_active_token(agent, status="completed")
                    active = None
            if active is None:
                idle.append(agent)
            else:
                action = active.next_action
                if action is not None and self._absolute_path(obs, state.position, (action,)) is None:
                    self._finalize_active_token(agent, status="interrupted")
                    self.interruptions += 1
                    self.async_fallbacks += 1
                    fallback.add(agent)

        # Priority order (clock - task_start_time, -agent) is invariant across
        # ticks unless a task_start_time changes, so cache the full ordering
        # and recompute only on goal changes or agent-count changes. In mixed
        # phase-2 environments only the token-chain agents are ordered.
        pool = range(len(self.states)) if getattr(self, "_token_agents", None) is None else sorted(self._token_agents)
        if order_dirty or len(self._priority_order) != len(pool):
            self._priority_order = sorted(pool, key=self._priority, reverse=True)

        if bool(getattr(self.cfg, "reset_recurrent_on_task", False)):
            self._reset_recurrent_agents(recurrent_resets)

        self._advance_dynamic_context(observations)
        assert self._dynamic_frame is not None
        # The stop head decides, from this tick's GRU state, whether each
        # running policy token ends before this tick's action. A
        # stop finalizes the token as a completed execution and makes the
        # agent idle for an immediate re-issue — there is no fixed issue
        # boundary. Oracle 2A tokens (oracle_remaining set) bypass learned
        # termination entirely.
        termination_key = "policy_termination" if self.system is not None else "stop"
        for agent, state in enumerate(self.states):
            active = state.active
            policy_rl_cap = (
                isinstance(self.system, PolicyRLToken)
                and active is not None
                and active.cursor >= self.system.policy_rl_config.token_cap
            )
            if (active is not None and active.source == "policy"
                    and state.oracle_remaining is None
                    and (policy_rl_cap or float(torch.sigmoid(
                        self._dynamic_frame[termination_key][agent]
                    )) > self.cfg.stop_threshold)):
                self._finalize_active_token(agent, active, status="completed")
                self.stop_reissues += 1
                self.policy_token_lengths.append(int(active.cursor))
                fallback.discard(agent)
                if agent not in idle:
                    idle.append(agent)
        # Phase-2 oracle 2A: fixed-duration tokens consume one atom per tick
        # and finalize once the expert segment is exhausted — without the
        # stop head. The last atom executed this tick, so the agent is idle
        # and re-decides immediately (fresh oracle code).
        for agent, state in enumerate(self.states):
            if state.oracle_remaining is None or state.oracle_remaining <= 0:
                continue
            active = state.active
            if active is None or active.source != "policy":
                continue
            state.oracle_remaining -= 1
            if state.oracle_remaining == 0:
                self._finalize_active_token(agent, active, status="completed")
                self.policy_token_lengths.append(int(active.cursor))
                fallback.discard(agent)
                if agent not in idle:
                    idle.append(agent)
        # Append one decoded atom to the surviving running tokens, strictly
        # after the stop check (stopped tokens are no longer active).
        self._decode_running_steps(observations, fallback)

        cap = self.cfg.token_commit_cap
        # Every idle agent decides immediately: no plan boundary, no
        # natural-finish gate. Only the token_commit_cap == 0 ablation (pure
        # PIBT fill) suppresses decisions.
        plan_roots = (
            []
            if cap == 0
            else [agent for agent in idle if agent not in fallback]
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
                committed = CandidateToken(candidate.code, safe_actions, "policy")
                self.states[agent].active = self._active_from_candidate(
                    agent, committed, path
                )
                self.states[agent].active.terminate_after = candidate.terminate_after
                self.states[agent].oracle_remaining = candidate.oracle_remaining
                self.policy_token_commits += 1

        # Agents whose token was interrupted (a statically illegal appended
        # atom, a reservation conflict, or a rejected plan) or never decided
        # have no active token and are kept moving by one-step PIBT fill.
        fallback.update(
            agent for agent, state in enumerate(self.states)
            if state.active is None
        )
        if soft_collision:
            actions: list[int] = []
            token_agents = getattr(self, "_token_agents", None)
            for agent, state in enumerate(self.states):
                # Mixed oracle evaluation overwrites non-token agents with
                # RHCR actions below; do not count their placeholders as waits.
                if token_agents is not None and agent not in token_agents:
                    actions.append(WAIT)
                    continue
                active = state.active
                if active is None or active.next_action is None:
                    actions.append(WAIT)
                    state.planned_position = state.position
                    self.wait_steps += 1
                    continue
                action = active.next_action
                actions.append(action)
                state.planned_position = apply_action(state.position, action)
                active.cursor += 1
            self.clock += 1
            if getattr(self, "_rhcr_action_cache", None) is not None:
                for agent in range(len(actions)):
                    if token_agents is not None and agent not in token_agents:
                        actions[agent] = int(self._rhcr_action_cache[agent])
            return actions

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
        if getattr(self, "_rhcr_action_cache", None) is not None:
            # Mixed phase-2 environment: the internal RHCR controller
            # executes every non-token agent's action directly.
            for agent in range(len(actions)):
                if self._token_agents is not None and agent not in self._token_agents:
                    actions[agent] = int(self._rhcr_action_cache[agent])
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

        if getattr(self, "_rhcr_controller", None) is not None:
            # Mixed phase-2 environment: advance the internal RHCR controller
            # for the non-token agents before the token chain runs.
            self._rhcr_action_cache = self._rhcr_controller.act(observations)

        return self._act_async_top1_pibt(observations, rewards)

    def get_additional_info(self) -> dict[str, float]:
        action_commits = self.policy_token_commits + self.pibt_steps + self.wait_steps
        return {
            "token_decisions": float(self.decisions),
            "token_policy_commit_count": float(self.policy_token_commits),
            # Committed length is one atom by construction; token_policy_mean_length
            # instead reports the executed length at stop time — the learned
            # re-plan period of the stop head.
            "token_policy_mean_length": float(np.mean(self.policy_token_lengths)) if self.policy_token_lengths else 0.0,
            "token_stop_reissues": float(self.stop_reissues),
            "token_wait_steps": float(self.wait_steps),
            "token_wait_step_ratio": self.wait_steps / max(action_commits, 1),
            "token_full_policy_completion_rate": self.full_policy_token_completions / max(self.policy_token_commits, 1),
            "token_effective_policy_length": float(np.mean(self.policy_token_executed_lengths)) if self.policy_token_executed_lengths else 0.0,
            "token_soft_collision_action_reverts": float(self.soft_collision_action_reverts),
            "token_policy_runtime": self.policy_inference_runtime,
            "token_decoder_runtime": self.decoder_runtime,
            "token_goal_visible_overrides": float(self.goal_visible_overrides),
            "token_pibt_runtime": self.pibt_runtime,
            "shuffle_logit_delta": float(np.mean(self.shuffle_logit_deltas)) if self.shuffle_logit_deltas else 0.0,
            "shuffle_action_change_rate": float(np.mean(self.shuffle_action_changes)) if self.shuffle_action_changes else 0.0,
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
            "token_inference_batches": float(len(self.inference_batch_sizes)),
            "token_mean_inference_batch_size": float(np.mean(self.inference_batch_sizes)) if self.inference_batch_sizes else 0.0,
            "token_policy_batches": float(self.policy_batches),
            "token_oracle_rhcr_calls": float(self.oracle_calls),
            "token_oracle_latents_generated": float(self.oracle_latents_generated),
            "token_oracle_runtime": self.oracle_runtime,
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
