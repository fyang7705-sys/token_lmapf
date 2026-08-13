from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Literal

import numpy as np
import torch

from .constants import ACTION_TO_DELTA, WAIT, apply_action
from .coordination import ActiveToken, AgentExecutionState, CandidateToken, PlanningTransaction
from .geometry import distance_field, distance_patch_from_field, mark_target_patch
from .models import load_policy, load_tokenizer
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
        top_k: int = 8
        # All agents receive policy tokens together at these synchronous
        # boundaries.  Agents whose token ends before the boundary are moved
        # by one-step PIBT, never by an asynchronous model invocation.
        plan_interval: int = 8
        # When enabled, discard unfinished tokens at every plan boundary so
        # all agents are replanned from the same world time. When disabled,
        # keep active tokens and issue policy tokens only to idle agents at a
        # plan boundary.
        synchronous_token_boundaries: bool = True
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
        # Token decoding is conditioned on the obstacle and distance patches.
        # Preserve this cache across episode resets for repeated conditions.
        self._decoded_token_cache: dict[tuple[bytes, int], list[int]] = {}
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
        self.prefix_token_lengths: list[int] = []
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
        self.transaction_rollbacks = 0
        self.policy_token_commits = 0
        self.prefix_token_commits = 0
        self.pibt_steps = 0
        self.wait_steps = 0
        self.local_recovery_sizes: list[int] = []
        self.inference_batch_sizes: list[int] = []
        self.plan_rounds = 0
        self.interval_pibt_steps = 0
        self.global_guidance_uses = 0
        self.global_distance_fields: dict[tuple[int, int], np.ndarray] = {}
        self.global_distance_field_cache_misses = 0
        self.global_guidance_precomputed = 0
        self.guidance_precompute_runtime = 0.0
        self.initialization_runtime = 0.0
        self.committed_field_progress: list[float] = []
        self.regressing_commitments = 0
        self.decoder_cache_hits = 0
        self.decoder_cache_misses = 0
        # These counters make it explicit that temporal Transformer inputs
        # come from feature cache records, not by re-encoding old patches.
        self.history_feature_cache_reads = 0
        self.history_feature_cache_writes = 0
        self.histories: list[deque[dict]] = []
        self.failure_log: list[dict] = []
        self._prepared_for_first_act = False

    def after_reset(self) -> None:
        pass

    def after_step(self, dones) -> None:
        pass

    def prepare(self, observations: list[dict]) -> None:
        """Initialize one episode before online runtime measurement starts."""
        self.reset_states()
        start = time.perf_counter()
        self._initialize(observations)
        self.initialization_runtime = time.perf_counter() - start
        self._prepared_for_first_act = True

    def _initialize(self, observations: list[dict]) -> None:
        self.histories = [deque(maxlen=self.policy.config.history_length) for _ in observations]
        self.states = []
        self.target_streams = []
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
        for agent, state in enumerate(self.states):
            self.reservations.force_hold(agent, self.clock, state.position)
        # Keep future-target guidance precomputed, but expose this as a
        # separate initialization phase rather than charging it to online
        # decision runtime.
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
        global_grid = np.asarray(obs["global_obstacles"]) if "global_obstacles" in obs else None
        local_grid = np.asarray(obs["obstacles"])
        radius = self.cfg.patch_radius
        path = [start]
        for action in actions:
            if action not in ACTION_TO_DELTA:
                return None
            destination = apply_action(path[-1], action)
            delta = (destination[0] - path[-1][0], destination[1] - path[-1][1])
            if abs(delta[0]) + abs(delta[1]) > 1:
                return None
            if global_grid is not None:
                if not (
                    0 <= destination[0] < global_grid.shape[0]
                    and 0 <= destination[1] < global_grid.shape[1]
                    and int(global_grid[destination]) == 0
                ):
                    return None
            else:
                x = destination[0] - start[0] + radius
                y = destination[1] - start[1] + radius
                if not (0 <= x < local_grid.shape[0] and 0 <= y < local_grid.shape[1] and int(local_grid[x, y]) == 0):
                    return None
            path.append(destination)
        return path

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

    def _candidate_input(
        self,
        obs: dict,
        agent: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bytes]:
        """Prepare one policy observation; policy/decode are batched later."""
        patch_np = np.asarray(obs["obstacles"], dtype=np.float32)
        # Mark an in-view goal in the model-facing static channel.  Keep the
        # original observation/global map untouched for legality and distance
        # computations; -1 is a free-cell sentinel understood by the model.
        state = self.states[agent]
        patch_np = mark_target_patch(patch_np, state.position, state.goal, radius=self.cfg.patch_radius)
        agents_np = np.asarray(obs["agents"], dtype=np.float32).copy()
        radius = self.cfg.patch_radius
        agents_np[radius, radius] = 0.0
        patch = torch.from_numpy(patch_np[None, None])
        dynamic = torch.from_numpy(agents_np[None, None])
        distance_np = self._distance_channel(obs, patch_np.shape)
        distance = torch.from_numpy(distance_np[None, None])
        relative_goal = (state.goal[0] - state.position[0], state.goal[1] - state.position[1])
        goal = torch.tensor(
            [[relative_goal[0] / patch_np.shape[0], relative_goal[1] / patch_np.shape[1]]],
            dtype=torch.float32,
        ).clamp(-2, 2)
        decoder_map = np.stack([patch_np, distance_np])
        return patch, goal, dynamic, distance, decoder_map.tobytes()

    def _field_progress(self, agent: int, actions: list[int]) -> float:
        """Static shortest-path progress of a complete macro in the global map.

        This is deliberately only a ranking signal.  Dynamic occupancy and the
        reservation table still decide whether a candidate can be committed.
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

    def _finalize_active_token(
        self,
        agent: int,
        active: ActiveToken | None = None,
        discard: bool = False,
        status: str = "completed",
    ) -> None:
        state = self.states[agent]
        active = active if active is not None else state.active
        if active is None:
            return
        if (
            not discard
            and active.source != "pibt"
            and active.feature is not None
            and (active.cursor > 0 or status == "completed")
        ):
            planned = max(1, len(active.actions))
            executed = active.cursor
            metadata = torch.tensor(
                [
                    planned / max(1, self.tokenizer.config.max_len),
                    executed / max(1, self.tokenizer.config.max_len),
                    active.progress / max(1, self.tokenizer.config.max_len),
                    float(status == "completed"),
                    float(status == "interrupted"),
                    float(active.source != "policy" or status == "pushed"),
                ],
                device=self.device,
            )
            self.histories[agent].append(
                {"feature": active.feature, "code": active.code, "metadata": metadata}
            )
            self.history_feature_cache_writes += 1
        if state.active is active:
            state.active = None

    @torch.inference_mode()
    def _candidates_batch(
        self,
        observations: list[dict],
        agents: list[int],
    ) -> tuple[dict[int, list[CandidateToken]], dict[int, torch.Tensor]]:
        """Score/decode all newly idle agents in one inference batch."""
        prepared = [self._candidate_input(observations[agent], agent) for agent in agents]
        patches = torch.cat([item[0] for item in prepared], dim=0).to(self.device)
        goals = torch.cat([item[1] for item in prepared], dim=0).to(self.device)
        dynamics = torch.cat([item[2] for item in prepared], dim=0).to(self.device)
        distances = torch.cat([item[3] for item in prepared], dim=0).to(self.device)
        history_features, history_codes, history_metadata, history_mask = self._history_batch(agents)
        logits, summaries = self.policy.forward_with_cached_history(
            patches,
            goals,
            dynamics,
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
        code_rows = top_codes.cpu().tolist()
        score_rows = log_probs.gather(1, top_codes).cpu().tolist()
        decoded: list[list[int] | None] = [None] * (len(agents) * count)
        misses: list[int] = []
        for row, (_, _, _, _, patch_key) in enumerate(prepared):
            for rank, code in enumerate(code_rows[row]):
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
                distances.index_select(0, source_rows),
                top_codes.reshape(-1)[misses],
                static_safe=bool(getattr(self.cfg, "static_safe_decode", True)),
            )
            for index, actions in zip(misses, decoded_misses):
                row = index // count
                code = int(top_codes.reshape(-1)[index])
                patch_key = prepared[row][4]
                cached_actions = list(actions)
                self._decoded_token_cache[(patch_key, code)] = cached_actions
                decoded[index] = cached_actions
        output: dict[int, list[CandidateToken]] = {}
        for row, agent in enumerate(agents):
            candidates: list[CandidateToken] = []
            for rank, code in enumerate(code_rows[row]):
                actions = decoded[row * count + rank]
                if actions is None:
                    continue
                candidates.append(CandidateToken(int(code), tuple(actions), float(score_rows[row][rank])))
            output[agent] = candidates
        return output, {agent: summaries[row].detach() for row, agent in enumerate(agents)}

    def _priority(self, agent: int) -> tuple[int, int]:
        return self.clock - self.states[agent].task_start_time, -agent

    def _plan_interval(self) -> int:
        return max(1, int(getattr(self.cfg, "plan_interval", 8)))

    def _is_plan_boundary(self) -> bool:
        return self.clock % self._plan_interval() == 0

    def _synchronous_token_boundaries(self) -> bool:
        return bool(getattr(self.cfg, "synchronous_token_boundaries", True))

    def _record_conflicts(self, conflicts: list[Conflict]) -> None:
        self.reservation_rejections += int(bool(conflicts))
        self.vertex_conflicts += sum(conflict.kind == "vertex" for conflict in conflicts)
        self.edge_conflicts += sum(conflict.kind == "edge_swap" for conflict in conflicts)

    def _ensure_candidates(
        self,
        observations: list[dict],
        agents: list[int],
        transaction: PlanningTransaction,
        candidate_cache: dict[int, list[CandidateToken]],
        summary_cache: dict[int, torch.Tensor],
    ) -> None:
        pending = sorted({agent for agent in agents if agent not in candidate_cache})
        if not pending:
            return
        candidates, summaries = self._candidates_batch(observations, pending)
        candidate_cache.update(candidates)
        summary_cache.update(summaries)
        self.decisions += len(pending)
        self.inference_batch_sizes.append(len(pending))

    def _active_from_candidate(
        self,
        agent: int,
        candidate: CandidateToken,
        path: list[tuple[int, int]],
        feature: torch.Tensor | None,
    ) -> ActiveToken:
        actions = list(candidate.actions)
        return ActiveToken(
            code=candidate.code,
            actions=candidate.actions,
            path=tuple(path),
            feature=feature,
            score=candidate.score,
            source=candidate.source,
            progress=self._field_progress(agent, actions),
        )

    def _safe_prefixes(
        self,
        agent: int,
        observations: list[dict],
        transaction: PlanningTransaction,
        candidates: list[CandidateToken],
    ) -> list[CandidateToken]:
        prefixes: dict[tuple[int, ...], CandidateToken] = {}
        start = self.states[agent].position
        for rank, candidate in enumerate(candidates):
            actions = candidate.actions
            safe_length = 0
            for length in range(1, len(actions) + 1):
                path = self._absolute_path(observations[agent], start, actions[:length])
                if path is None or transaction.table.conflicts(agent, self.clock, path, hold_end=False):
                    break
                safe_length = length
            for length in range(1, safe_length + 1):
                prefix = actions[:length]
                score = candidate.score - rank * 1e-9
                item = CandidateToken(self.policy.config.codebook_size, prefix, score, "prefix")
                previous = prefixes.get(prefix)
                if previous is None or item.score > previous.score:
                    prefixes[prefix] = item

        def ranking(item: CandidateToken) -> tuple[int, float, float]:
            return len(item.actions), self._field_progress(agent, list(item.actions)), item.score

        return sorted(prefixes.values(), key=ranking, reverse=True)

    def _commit_root_token(
        self,
        agent: int,
        observations: list[dict],
        transaction: PlanningTransaction,
        candidates: list[CandidateToken],
        feature: torch.Tensor,
    ) -> bool:
        """Commit an unblocked Token, then its longest reservable prefix.

        Token candidates never displace other robots.  A conflict is carried
        by the prefix until it reaches the next atomic action, where the local
        PIBT resolver takes over.
        """
        for candidate in candidates:
            path = self._absolute_path(observations[agent], self.states[agent].position, candidate.actions)
            if path is None:
                self.static_rejections += 1
                continue
            conflicts = transaction.table.conflicts(agent, self.clock, path)
            self._record_conflicts(conflicts)
            if not conflicts:
                active = self._active_from_candidate(agent, candidate, path, feature)
                if transaction.stage_plan(agent, self.clock, active, transaction.reasons.get(agent, "planned")):
                    return True

        for candidate in self._safe_prefixes(agent, observations, transaction, candidates):
            path = self._absolute_path(observations[agent], self.states[agent].position, candidate.actions)
            assert path is not None
            active = self._active_from_candidate(agent, candidate, path, feature)
            if transaction.stage_plan(agent, self.clock, active, transaction.reasons.get(agent, "planned")):
                return True
        return False

    def _pibt_actions(self, agent: int, preferred: tuple[int, ...] = ()) -> list[int]:
        ordered = list(dict.fromkeys(
            action for action in preferred if action in ACTION_TO_DELTA and action != WAIT
        ))
        moves = [action for action in ACTION_TO_DELTA if action != WAIT and action not in ordered]
        moves.sort(key=lambda action: (-self._field_progress(agent, [action]), action))
        return ordered + moves + [WAIT]

    def _pibt_active(self, agent: int, action: int, observations: list[dict]) -> ActiveToken | None:
        candidate = CandidateToken(
            self.policy.config.codebook_size,
            (action,),
            float(self._field_progress(agent, [action])),
            "wait" if action == WAIT else "pibt",
        )
        path = self._absolute_path(observations[agent], self.states[agent].position, candidate.actions)
        if path is None:
            self.static_rejections += 1
            return None
        return self._active_from_candidate(agent, candidate, path, None)

    def _run_local_pibt(
        self,
        root: int,
        preferred: tuple[int, ...],
        observations: list[dict],
        transaction: PlanningTransaction,
    ) -> bool:
        """Resolve one atomic local conflict component with PIBT-style inheritance."""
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
            return True
        transaction.rollback(marker)
        self.pibt_failures += 1
        return False

    def _stage_component_wait(
        self,
        root: int,
        observations: list[dict],
        transaction: PlanningTransaction,
    ) -> bool:
        """Atomically wait the local reservation dependency component.

        This is the final fallback after local PIBT fails.  An existing plan
        may enter the root's current cell, so waiting only the root is not
        reservable.  Withdraw every plan that depends on a component member's
        current cell, then commit one real WAIT for every member together.
        """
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
            pending.extend(conflict.other_agent for conflict in conflicts if conflict.other_agent not in component)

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
            reason = transaction.reasons.get(agent, "planned")
            if previous is not None and previous is not active:
                self._finalize_active_token(agent, previous, status="interrupted")
                self.interruptions += 1
            state.active = active
            if active is None:
                continue
            self.committed_field_progress.append(active.progress)
            self.regressing_commitments += int(active.progress < 0)
            if active.source == "policy":
                self.policy_token_commits += 1
                self.policy_token_lengths.append(len(active.actions))
            elif active.source == "prefix":
                self.prefix_token_commits += 1
                self.prefix_token_lengths.append(len(active.actions))
            elif active.source == "pibt":
                self.pibt_steps += 1
            else:
                self.wait_steps += 1
        transaction.commit()
        self.transaction_commits += 1

    def act(self, observations, rewards=None, dones=None, info=None, skip_agents=None):
        reset_observation = bool(observations[0].get("after_reset", False))
        if not self.states or (reset_observation and not self._prepared_for_first_act):
            self.prepare(observations)
        self._prepared_for_first_act = False

        self.reservations.clear_before(self.clock + 1)
        issue_boundary = self._is_plan_boundary()
        events: dict[int, str] = {}
        for agent, obs in enumerate(observations):
            state = self.states[agent]
            actual_position, observed_goal = self._synchronize(agent, obs)
            mismatch = actual_position != state.planned_position
            reward = 0.0 if rewards is None else float(rewards[agent])
            new_task = observed_goal != state.goal or reward > 0
            state.position = actual_position
            state.planned_position = actual_position

            if mismatch:
                self.position_mismatches += 1
                self._finalize_active_token(agent, discard=True)
                events[agent] = "position_mismatch"
            if new_task:
                self.goal_changes += 1
                state.goal = observed_goal
                state.task_start_time = self.clock
                self.histories[agent].clear()
                self._finalize_active_token(agent, discard=True)
                events[agent] = "goal_change"
            else:
                state.goal = observed_goal

            active = state.active
            if active is not None and active.finished:
                self._finalize_active_token(agent, status="completed")
                events.setdefault(agent, "completed")
                active = None
            if active is not None:
                action = active.next_action
                if action is None or self._absolute_path(obs, state.position, (action,)) is None:
                    self._finalize_active_token(agent, status="interrupted")
                    self.interruptions += 1
                    events[agent] = "invalid_action"
            if state.active is None:
                events.setdefault(agent, "idle")

            # In synchronous mode, discard any remaining suffix at the plan
            # boundary so every agent receives a token at the same world time.
            # Otherwise active tokens keep executing; only idle agents enter
            # the boundary transaction and receive a new policy token.
            if issue_boundary and self._synchronous_token_boundaries():
                if state.active is not None:
                    self._finalize_active_token(agent, status="interrupted")
                    self.interruptions += 1
                events[agent] = "token_boundary"

        if events:
            transaction = PlanningTransaction(self.reservations)
            roots = set(events)
            for agent in roots:
                state = self.states[agent]
                transaction.stage_hold(agent, self.clock, state.position, events[agent])

            candidate_cache: dict[int, list[CandidateToken]] = {}
            summary_cache: dict[int, torch.Tensor] = {}
            if issue_boundary:
                self._ensure_candidates(
                    observations, sorted(roots), transaction, candidate_cache, summary_cache
                )
                self.plan_rounds += 1
                for agent in sorted(roots, key=self._priority, reverse=True):
                    if transaction.plans.get(agent) is not None:
                        continue
                    candidates = candidate_cache[agent]
                    if not self._commit_root_token(
                        agent,
                        observations,
                        transaction,
                        candidates,
                        summary_cache[agent],
                    ):
                        preferred = tuple(
                            candidate.actions[0]
                            for candidate in candidates
                            if candidate.actions and candidate.actions[0] != WAIT
                        )
                        if not self._run_local_pibt(agent, preferred, observations, transaction):
                            if not self._stage_component_wait(agent, observations, transaction):
                                raise RuntimeError("local conflict component has no collision-free WAIT transaction")
                for agent in sorted(roots, key=self._priority, reverse=True):
                    if transaction.plans.get(agent) is not None:
                        continue
                    self.interval_pibt_steps += 1
                    if not self._run_local_pibt(agent, (), observations, transaction):
                        if not self._stage_component_wait(agent, observations, transaction):
                            raise RuntimeError("local conflict component has no collision-free WAIT transaction")
            else:
                for agent in sorted(roots, key=self._priority, reverse=True):
                    if transaction.plans.get(agent) is not None:
                        continue
                    self.interval_pibt_steps += 1
                    if not self._run_local_pibt(agent, (), observations, transaction):
                        if not self._stage_component_wait(agent, observations, transaction):
                            raise RuntimeError("local conflict component has no collision-free WAIT transaction")
            self._commit_transaction(transaction)

        actions: list[int] = []
        for state in self.states:
            active = state.active
            if active is None or active.next_action is None:
                raise RuntimeError("transaction committed without a next atomic action")
            action = active.next_action
            actions.append(action)
            state.planned_position = apply_action(state.position, action)
            active.cursor += 1
        self.clock += 1
        return actions

    def get_additional_info(self) -> dict[str, float]:
        action_commits = (
            self.policy_token_commits
            + self.prefix_token_commits
            + self.pibt_steps
            + self.wait_steps
        )
        return {
            "token_decisions": float(self.decisions),
            "token_policy_commit_count": float(self.policy_token_commits),
            "token_policy_mean_length": float(np.mean(self.policy_token_lengths)) if self.policy_token_lengths else 0.0,
            "token_prefix_commit_count": float(self.prefix_token_commits),
            "token_prefix_mean_length": float(np.mean(self.prefix_token_lengths)) if self.prefix_token_lengths else 0.0,
            "token_pibt_steps": float(self.pibt_steps),
            "token_pibt_step_ratio": self.pibt_steps / max(action_commits, 1),
            "token_wait_steps": float(self.wait_steps),
            "token_wait_step_ratio": self.wait_steps / max(action_commits, 1),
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
            "token_transaction_commits": float(self.transaction_commits),
            "token_transaction_rollbacks": float(self.transaction_rollbacks),
            "token_mean_local_recovery_size": float(np.mean(self.local_recovery_sizes)) if self.local_recovery_sizes else 0.0,
            "token_inference_batches": float(len(self.inference_batch_sizes)),
            "token_mean_inference_batch_size": float(np.mean(self.inference_batch_sizes)) if self.inference_batch_sizes else 0.0,
            "plan_interval": float(self._plan_interval()),
            "plan_rounds": float(self.plan_rounds),
            "plan_interval_pibt_steps": float(self.interval_pibt_steps),
            "token_global_guidance_uses": float(self.global_guidance_uses),
            "token_guidance_precomputed": float(self.global_guidance_precomputed),
            "token_initialization_runtime": self.initialization_runtime,
            "token_guidance_precompute_runtime": self.guidance_precompute_runtime,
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
