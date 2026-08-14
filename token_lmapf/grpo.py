"""Joint-token GRPO using the online reservation/PIBT execution semantics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import json
import random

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


def _load_training_worlds(
    data_dir: Path, num_agents: int, state_stride: int = 8,
) -> list[CounterfactualWorld]:
    worlds = []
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
            episode_steps = min(len(agent["positions"]) for agent in agents)
            stride = max(1, int(state_stride))
            for time in range(0, episode_steps, stride):
                streams = []
                for agent in agents:
                    stream = []
                    for target in agent["targets"][time:]:
                        value = tuple(int(v) for v in target)
                        if not stream or value != stream[-1]:
                            stream.append(value)
                    streams.append(stream or [tuple(int(v) for v in agent["targets"][-1])])
                worlds.append(CounterfactualWorld(
                    grid,
                    [tuple(int(v) for v in agent["positions"][time]) for agent in agents],
                    streams,
                    distance_fields=fields,
                ))
    if not worlds:
        raise ValueError(f"no training episode contains grpo.train_num_agents={num_agents}")
    return worlds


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


def _logits(policy: RecurrentDualTokenPolicy, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return policy(batch["patch"], batch["goal"], batch["dynamic"], batch["distance"])


def _logits_and_summaries(
    policy: RecurrentDualTokenPolicy, batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    logits, state, _ = policy(
        batch["patch"], batch["goal"], batch["dynamic"], batch["distance"], return_state=True
    )
    return logits, state


def _mixture_probs(logits: torch.Tensor, cfg: dict) -> torch.Tensor:
    policy_weight = float(cfg.get("policy_sample_probability", 0.7))
    entropy_weight = float(cfg.get("entropy_sample_probability", 0.2))
    uniform_weight = 1.0 - policy_weight - entropy_weight
    if min(policy_weight, entropy_weight, uniform_weight) < 0:
        raise ValueError("GRPO sampling probabilities must be non-negative and sum to at most one")
    temperature = float(cfg.get("entropy_temperature", 1.5))
    if temperature <= 0:
        raise ValueError("grpo.entropy_temperature must be positive")
    size = logits.shape[-1]
    return (
        policy_weight * torch.softmax(logits, -1)
        + entropy_weight * torch.softmax(logits / temperature, -1)
        + uniform_weight * torch.full_like(logits, 1.0 / size)
    )


def _finalize(snapshot: ExecutorSnapshot, agent: int, status: str, max_len: int) -> None:
    del status, max_len
    snapshot.active_actions[agent] = None
    snapshot.active_codes[agent] = None
    snapshot.active_starts[agent] = 0
    snapshot.cursors[agent] = 0


def _decision_agents(snapshot: ExecutorSnapshot, max_len: int, plan_interval: int = 5) -> list[int]:
    idle = []
    for agent, actions in enumerate(snapshot.active_actions):
        if actions is None or snapshot.cursors[agent] >= len(actions):
            if actions is not None:
                _finalize(snapshot, agent, "completed", max_len)
            idle.append(agent)
    if snapshot.clock % max(1, int(plan_interval)) != 0:
        return []
    return idle


@torch.no_grad()
def _issue_codes(
    snapshot: ExecutorSnapshot, agents: list[int], codes: torch.Tensor,
    tokenizer: DynamicDualVQVAE, batch: dict[str, torch.Tensor], summaries: torch.Tensor,
) -> None:
    # Preserve the raw token. Safety is an executor concern: commit its
    # longest legal prefix instead of rewriting individual decoder actions.
    decoded = tokenizer.decode_codes(
        batch["patch"], batch["distance"], codes, static_safe=False,
        dynamic=batch["dynamic"], recurrent_context=summaries,
    )
    for row, (agent, actions) in enumerate(zip(agents, decoded)):
        position = snapshot.world.positions[agent]
        safe: list[int] = []
        for action in actions:
            if action not in ACTION_TO_DELTA:
                break
            destination = apply_action(position, action)
            inside = (
                0 <= destination[0] < snapshot.world.grid.shape[0]
                and 0 <= destination[1] < snapshot.world.grid.shape[1]
            )
            if not inside or snapshot.world.grid[destination] != 0:
                break
            safe.append(action)
            position = destination
        if not safe:
            continue
        snapshot.active_actions[agent] = tuple(safe)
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
    snapshot.clock += 1
    snapshot.interventions_since_boundary += stats.safety_interventions
    return stats


@torch.no_grad()
def _rollout(
    snapshot: ExecutorSnapshot, branch_agents: list[int], branch_codes: torch.Tensor,
    policy: RecurrentDualTokenPolicy, tokenizer: DynamicDualVQVAE, radius: int, horizon: int,
    stall_threshold: int, plan_interval: int, device: torch.device,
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
        decisions = _decision_agents(snapshot, tokenizer.config.max_len, plan_interval)
        all_agents = list(range(count))
        full_batch = _policy_inputs(snapshot, all_agents, radius, device)
        logits_all, states_all, _ = policy(
            full_batch["patch"], full_batch["goal"], full_batch["dynamic"], full_batch["distance"],
            hidden=snapshot.recurrent_hidden, return_state=True,
        )
        snapshot.recurrent_hidden = states_all.detach()
        if decisions:
            rows = torch.tensor(decisions, device=device)
            batch = {name: value.index_select(0, rows) for name, value in full_batch.items()}
            logits, summaries = logits_all.index_select(0, rows), states_all.index_select(0, rows)
        if decisions:
            codes = logits.argmax(-1)
            if first:
                codes = codes.clone()
                for branch_row, agent in enumerate(branch_agents):
                    if agent in decisions:
                        codes[decisions.index(agent)] = branch_codes[branch_row]
            _issue_codes(snapshot, decisions, codes, tokenizer, batch, summaries)
        first = False
        proposed = []
        for agent, actions in enumerate(snapshot.active_actions):
            if actions is None:
                proposed.append(WAIT)
            else:
                proposed.append(actions[snapshot.cursors[agent]])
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


def _group_reward(stats: RolloutStats, agents: list[int], weights: dict) -> float:
    selected = np.asarray(agents, dtype=np.int64)
    return float(
        float(weights.get("completion", 2.0)) * stats.per_agent_completion[selected].sum()
        + float(weights.get("progress", 0.5)) * stats.per_agent_progress[selected].sum()
        - float(weights.get("safety_intervention", 1.5))
        * stats.per_agent_safety_intervention[selected].sum()
        - float(weights.get("stall", 0.5)) * stats.per_agent_stall[selected].sum()
    )


def _agent_rewards(stats: RolloutStats, agents: list[int], weights: dict) -> np.ndarray:
    selected = np.asarray(agents, dtype=np.int64)
    return (
        float(weights.get("completion", 2.0)) * stats.per_agent_completion[selected]
        + float(weights.get("progress", 0.5)) * stats.per_agent_progress[selected]
        - float(weights.get("safety_intervention", 1.5))
        * stats.per_agent_safety_intervention[selected]
        - float(weights.get("stall", 0.5)) * stats.per_agent_stall[selected]
    ).astype(np.float32)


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
    """Train joint token choices; each sibling resamples only the decision set."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    base = load_dynamic_policy(str(policy_path), device)
    if not isinstance(tokenizer, DynamicDualVQVAE):
        raise ValueError("GRPO only supports dynamic_dual tokenizers")
    reference = copy.deepcopy(base).eval()
    checkpoint = run_dir / "models" / "policy_event_prefix_grpo.pt"
    if bool(cfg.get("resume", True)) and checkpoint.exists():
        policy = load_dynamic_policy(str(checkpoint), device)
        if policy.config != base.config:
            raise ValueError("GRPO resume checkpoint does not match the configured supervised policy")
    else:
        policy = copy.deepcopy(base).eval()
    worlds = _load_training_worlds(
        data_dir, int(cfg["train_num_agents"]), int(cfg.get("state_stride", 8)),
    )
    group_size = int(cfg.get("group_size", 8))
    horizon = int(cfg.get("rollout_horizon", 16))
    plan_interval = int(cfg.get("plan_interval", 5))
    backbone = list(policy.shared_context.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    heads = [parameter for parameter in policy.parameters() if id(parameter) not in backbone_ids]
    optimizer = torch.optim.Adam([
        {"params": backbone, "lr": float(cfg.get("learning_rate", 1e-5)) * float(cfg.get("backbone_lr_scale", .1))},
        {"params": heads, "lr": float(cfg.get("learning_rate", 1e-5))},
    ])
    clip = float(cfg.get("clip_epsilon", 0.2)); beta = float(cfg.get("kl_beta", 0.01))
    reward_weights = cfg.get("reward", {})
    metrics = []
    for iteration in range(1, int(cfg.get("iterations", 200)) + 1):
        # PPO's behavior policy is frozen for the complete sibling group;
        # the KL anchor remains the original supervised policy.
        old_policy = copy.deepcopy(policy).eval()
        world = random.choice(worlds).clone()
        root = ExecutorSnapshot(
            world, [None] * len(world.positions), [0] * len(world.positions),
            [None] * len(world.positions), [0] * len(world.positions), None,
        )
        decision_set = _decision_agents(root, tokenizer.config.max_len, plan_interval)
        # Future-GRPO: siblings differ in one focal agent only. All other
        # policies, commitments and future rollout randomness remain fixed.
        agents = [random.choice(decision_set)]
        batch = _policy_inputs(root, agents, patch_radius, device)
        with torch.no_grad():
            old_logits = _logits(old_policy, batch)
            reference_logits, reference_summary = _logits_and_summaries(reference, batch)
            old_dist = torch.distributions.Categorical(probs=_mixture_probs(old_logits, cfg))
            code_groups = []
            for _ in range(group_size):
                code_groups.append(old_dist.sample())
            # Keep the sibling as a joint sample for rollout/reward, but apply
            # GRPO per sampled token (analogous to per-token language GRPO).
            # A product over dozens of agents makes PPO ratios saturate.
            old_logp = torch.stack([old_dist.log_prob(codes) for codes in code_groups])
            rewards = []
            agent_rewards = []
            raw = []
            for codes in code_groups:
                stats = _rollout(root.clone(), agents, codes, old_policy, tokenizer, patch_radius, horizon,
                                 int(cfg.get("stall_threshold", 4)), plan_interval, device)
                reward = _group_reward(stats, agents, reward_weights)
                rewards.append(reward)
                agent_rewards.append(_agent_rewards(stats, agents, reward_weights))
                raw.append(stats)
            rewards_t = torch.tensor(rewards, device=device)
            agent_rewards_t = torch.from_numpy(np.stack(agent_rewards)).to(device)
            advantages = (agent_rewards_t - agent_rewards_t.mean(0, keepdim=True)) / agent_rewards_t.std(
                0, unbiased=False, keepdim=True
            ).clamp_min(1e-6)
            # Online execution is deterministic top-1. Evaluate it as an
            # explicit no-regression sibling for the auxiliary target, while
            # keeping it out of PPO ratios because it was not sampled from q.
            greedy_codes = old_logits.argmax(-1)
            greedy_stats = _rollout(
                root.clone(), agents, greedy_codes, old_policy, tokenizer,
                patch_radius, horizon, int(cfg.get("stall_threshold", 4)), plan_interval, device,
            )
            greedy_reward = _group_reward(greedy_stats, agents, reward_weights)
            greedy_agent_rewards = torch.from_numpy(
                _agent_rewards(greedy_stats, agents, reward_weights)
            ).to(device)
        for _ in range(int(cfg.get("update_epochs", 1))):
            logits, policy_summary = _logits_and_summaries(policy, batch)
            context_anchor = nn.functional.mse_loss(policy_summary, reference_summary)
            distribution = torch.distributions.Categorical(probs=_mixture_probs(logits, cfg))
            logp = torch.stack([distribution.log_prob(codes) for codes in code_groups])
            ratio = (logp - old_logp).exp()
            surrogate = torch.minimum(
                ratio * advantages,
                ratio.clamp(1 - clip, 1 + clip) * advantages,
            )
            ref_log_probs = torch.log_softmax(reference_logits, -1)
            policy_log_probs = torch.log_softmax(logits, -1)
            kl = (policy_log_probs.exp() * (policy_log_probs - ref_log_probs)).sum(-1).mean()
            # The best sibling is a counterfactual label for every agent in
            # this decision set. This auxiliary term substantially improves
            # sample efficiency when group rewards are close and normalized
            # GRPO advantages alone are nearly zero.
            sampled_codes = torch.stack(code_groups)
            best_rows = agent_rewards_t.argmax(0)
            columns = torch.arange(len(agents), device=device)
            best_codes = sampled_codes[best_rows, columns]
            sampled_agent_best = agent_rewards_t[best_rows, columns]
            best_codes = torch.where(
                greedy_agent_rewards >= sampled_agent_best, greedy_codes, best_codes
            )
            distill = nn.functional.cross_entropy(logits, best_codes)
            loss = (
                -surrogate.mean() + beta * kl
                + float(cfg.get("best_sibling_weight", 0.25)) * distill
                + float(cfg.get("context_anchor_weight", 0.01)) * context_anchor
            )
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), float(cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
        row = {
            "iteration": iteration, "loss": float(loss.detach()), "reward_mean": float(rewards_t.mean()),
            "reward_std": float(rewards_t.std(unbiased=False)), "kl": float(kl.detach()),
            "completion_mean": float(np.mean([x.completions for x in raw])),
            "safety_intervention_mean": float(np.mean([x.safety_interventions for x in raw])),
            "progress_mean": float(np.mean([x.progress for x in raw])),
            "decision_agents": len(agents),
            "best_sibling_loss": float(distill.detach()),
            "greedy_reward": float(greedy_reward),
            "sample_beats_greedy": bool(float(rewards_t.max()) > greedy_reward),
            "context_anchor": float(context_anchor.detach()),
        }
        metrics.append(row)
        print(json.dumps(row))
        save_every = int(cfg.get("save_every", 25))
        if save_every > 0 and iteration % save_every == 0:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(policy.checkpoint(), checkpoint.with_name(f"{checkpoint.stem}_iter{iteration:04d}.pt"))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.checkpoint(), checkpoint)
    result = {"config": cfg, "iterations": metrics, "checkpoint": str(checkpoint)}
    metrics_path = run_dir / "metrics" / "grpo.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
