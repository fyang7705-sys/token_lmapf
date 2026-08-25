from __future__ import annotations

import gc
import json
import math
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .constants import apply_action
from .dynamic_models import (
    PolicyRLConfig,
    PolicyRLToken,
    load_policy_rl_checkpoint,
    migrate_policy_rl_source,
)
from .online_learning import (
    _cached_distance_field,
    _configure_rollout_worker,
    _decoder_rl_agent_frames_vectorized,
    _decoder_rl_reservation_pibt_actions,
    _rollout_map_key,
    _sample_distinct_scenario_jobs,
    load_rollout_distance_fields,
    preprocess_rollout_distance_fields,
)
from .ppo import PPOTrainerBase
from .reservation import ReservationTable


class BoundaryReason(str, Enum):
    NATURAL_STOP = "NATURAL_STOP"
    TASK_CHANGE = "TASK_CHANGE"
    STATIC_REJECTION = "STATIC_REJECTION"
    RESERVATION_REJECTION = "RESERVATION_REJECTION"
    PIBT_INTERRUPTION = "PIBT_INTERRUPTION"
    TOKEN_CAP = "TOKEN_CAP"
    EPISODE_TERMINAL = "EPISODE_TERMINAL"
    TIME_LIMIT_TERMINAL = "TIME_LIMIT_TERMINAL"


@dataclass
class CentralState:
    focal_index: int
    hidden: torch.Tensor
    active_latents: torch.Tensor
    normalized_age: torch.Tensor
    normalized_position: torch.Tensor
    relative_goal: torch.Tensor
    active: torch.Tensor
    interrupted: torch.Tensor
    remaining_time: float


@dataclass
class CentralStateBatch:
    focal_rows: torch.Tensor
    hidden: torch.Tensor
    active_latents: torch.Tensor
    normalized_age: torch.Tensor
    normalized_position: torch.Tensor
    relative_goal: torch.Tensor
    active: torch.Tensor
    interrupted: torch.Tensor
    focal_hidden: torch.Tensor
    agent_tuples: torch.Tensor
    mask: torch.Tensor
    remaining_time: torch.Tensor

    def to_states(self) -> list[CentralState]:
        focal_rows = self.focal_rows.cpu().tolist()
        hidden = self.hidden.detach().cpu()
        active_latents = self.active_latents.detach().cpu()
        normalized_age = self.normalized_age.cpu()
        normalized_position = self.normalized_position.cpu()
        relative_goal = self.relative_goal.cpu()
        active = self.active.cpu()
        interrupted = self.interrupted.cpu()
        remaining_time = self.remaining_time.cpu().tolist()
        return [
            CentralState(
                focal_index=int(focal_rows[row]),
                hidden=hidden,
                active_latents=active_latents,
                normalized_age=normalized_age,
                normalized_position=normalized_position,
                relative_goal=relative_goal,
                active=active,
                interrupted=interrupted,
                remaining_time=float(remaining_time[row]),
            )
            for row in range(len(focal_rows))
        ]


@dataclass
class TokenTransition:
    agent_id: int
    start_tick: int
    end_tick_exclusive: int
    duration: int
    local_hidden: torch.Tensor
    local_spatial: torch.Tensor
    central_state: CentralState
    latent_mean: torch.Tensor
    latent_std: torch.Tensor
    sampled_latent: torch.Tensor
    old_log_prob: float
    old_value: float
    tick_rewards: list[float]
    start_potential: float
    end_potential: float
    token_reward: float
    next_central_state: CentralState
    next_value: float
    boundary_reason: BoundaryReason
    episode_terminal: bool
    return_target: float = 0.0
    advantage: float = 0.0


@dataclass
class _OpenToken:
    agent_id: int
    start_tick: int
    local_hidden: torch.Tensor
    local_spatial: torch.Tensor
    central_state: CentralState
    latent_mean: torch.Tensor
    latent_std: torch.Tensor
    sampled_latent: torch.Tensor
    old_log_prob: float
    old_value: float
    start_potential: float
    tick_rewards: list[float]


def gaussian_log_prob(
    latent: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
) -> torch.Tensor:
    return torch.distributions.Normal(mean, std).log_prob(latent).sum(-1)


def joint_gaussian_kl(
    mean: torch.Tensor,
    std: torch.Tensor,
    reference_mean: torch.Tensor,
    reference_std: torch.Tensor,
) -> torch.Tensor:
    return (
        torch.log(reference_std / std)
        + (std.square() + (mean - reference_mean).square())
        / (2.0 * reference_std.square())
        - 0.5
    ).sum(-1)


def boundary_potential(distance: float | None, height: int, width: int) -> float:
    if distance is None:
        return -1.0
    return -float(np.clip(distance / float(height + width), 0.0, 1.0))


def token_reward(
    tick_rewards: list[float],
    start_potential: float,
    end_potential: float,
    gamma: float,
    potential_weight: float,
) -> float:
    duration = len(tick_rewards)
    base = sum((float(gamma) ** tick) * reward for tick, reward in enumerate(tick_rewards))
    shaping = float(potential_weight) * (
        (float(gamma) ** duration) * float(end_potential) - float(start_potential)
    )
    return float(base + shaping)


def duration_limited_returns(
    transitions: list[TokenTransition],
    gamma: float,
    n_step_tokens: int,
    n_step_max_ticks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    returns: list[float] = []
    advantages: list[float] = []
    for start in range(len(transitions)):
        total = 0.0
        elapsed = 0
        included = 0
        terminal = False
        index = start
        while index < len(transitions):
            transition = transitions[index]
            total += (float(gamma) ** elapsed) * transition.token_reward
            elapsed += transition.duration
            included += 1
            terminal = transition.episode_terminal
            index += 1
            if terminal or included >= int(n_step_tokens) or elapsed >= int(n_step_max_ticks):
                break
        if not terminal:
            bootstrap = (
                transitions[index].old_value
                if index < len(transitions)
                else transitions[index - 1].next_value
            )
            total += (float(gamma) ** elapsed) * bootstrap
        returns.append(total)
        advantages.append(total - transitions[start].old_value)
    return torch.tensor(returns, dtype=torch.float32), torch.tensor(advantages, dtype=torch.float32)


def assert_token_coverage(
    transitions: list[TokenTransition], num_agents: int, executed_steps: int,
) -> None:
    for agent in range(num_agents):
        row = sorted(
            (transition for transition in transitions if transition.agent_id == agent),
            key=lambda transition: transition.start_tick,
        )
        cursor = 0
        for transition in row:
            assert transition.duration == transition.end_tick_exclusive - transition.start_tick
            assert transition.start_tick == cursor
            assert len(transition.tick_rewards) == transition.duration
            cursor = transition.end_tick_exclusive
        assert cursor == executed_steps


def _central_state_batch(
    focal_rows: torch.Tensor,
    h: torch.Tensor,
    active_latents: torch.Tensor,
    active_ages: torch.Tensor,
    initialized: torch.Tensor,
    pending_reason: list[BoundaryReason | None],
    positions: list[tuple[int, int]],
    goals: list[tuple[int, int]],
    grid_shape: tuple[int, int],
    tick: int,
    rollout_steps: int,
    token_cap: int,
) -> CentralStateBatch:
    count = len(positions)
    age = active_ages.to(h.dtype) / float(token_cap)
    position = torch.tensor(positions, device=h.device, dtype=h.dtype)
    goal = torch.tensor(goals, device=h.device, dtype=h.dtype)
    scale = h.new_tensor(grid_shape)
    normalized_position = position / scale
    relative_position = (
        position.unsqueeze(0) - position.index_select(0, focal_rows).unsqueeze(1)
    ) / scale
    relative_goal = (goal - position) / scale
    active = initialized.to(h.dtype)
    interrupted = torch.tensor(
        [reason is not None for reason in pending_reason], device=h.device, dtype=h.dtype,
    )
    batch = int(focal_rows.numel())
    focal_flag = F.one_hot(focal_rows, num_classes=count).to(h.dtype)
    shared_flags = torch.stack((active, interrupted), -1)
    flags = torch.cat((
        shared_flags.unsqueeze(0).expand(batch, -1, -1),
        focal_flag.unsqueeze(-1),
    ), -1)
    tuples = torch.cat((
        h.detach().unsqueeze(0).expand(batch, -1, -1),
        active_latents.detach().unsqueeze(0).expand(batch, -1, -1),
        age[None, :, None].expand(batch, -1, -1),
        relative_position,
        relative_goal.unsqueeze(0).expand(batch, -1, -1),
        flags,
    ), -1)
    return CentralStateBatch(
        focal_rows=focal_rows,
        hidden=h.detach(),
        active_latents=active_latents.detach(),
        normalized_age=age,
        normalized_position=normalized_position,
        relative_goal=relative_goal,
        active=active,
        interrupted=interrupted,
        focal_hidden=h.index_select(0, focal_rows).detach(),
        agent_tuples=tuples,
        mask=torch.ones(batch, count, dtype=torch.bool, device=h.device),
        remaining_time=h.new_full(
            (batch,), float(rollout_steps - tick) / float(rollout_steps),
        ),
    )


def _preissuance_snapshot(
    active_latents: torch.Tensor,
    active_ages: torch.Tensor,
    initialized: torch.Tensor,
    boundary_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    latents = active_latents.clone()
    ages = active_ages.clone()
    active = initialized.clone()
    latents.index_fill_(0, boundary_rows, 0.0)
    ages.index_fill_(0, boundary_rows, 0)
    active.index_fill_(0, boundary_rows, False)
    return latents, ages, active


def _absorbing_state(hidden_dim: int, tuple_dim: int) -> CentralState:
    latent_dim = tuple_dim - hidden_dim - 8
    return CentralState(
        focal_index=0,
        hidden=torch.zeros(1, hidden_dim),
        active_latents=torch.zeros(1, latent_dim),
        normalized_age=torch.zeros(1),
        normalized_position=torch.zeros(1, 2),
        relative_goal=torch.zeros(1, 2),
        active=torch.zeros(1),
        interrupted=torch.zeros(1),
        remaining_time=0.0,
    )


def _proposal_boundary_reasons(
    grid: np.ndarray,
    positions: list[tuple[int, int]],
    proposed_actions: list[int],
    applied_actions: list[int],
    task_start_ticks: list[int],
    tick: int,
) -> list[BoundaryReason | None]:
    table = ReservationTable()
    roots: set[int] = set()
    static: set[int] = set()
    order = sorted(
        range(len(positions)),
        key=lambda agent: (tick - task_start_ticks[agent], -agent),
        reverse=True,
    )
    for agent in order:
        destination = apply_action(positions[agent], proposed_actions[agent])
        if not (
            0 <= destination[0] < grid.shape[0]
            and 0 <= destination[1] < grid.shape[1]
            and int(grid[destination]) == 0
        ):
            static.add(agent)
            continue
        path = [positions[agent], destination]
        if table.replace_plan(agent, tick, path):
            roots.add(agent)
    reasons: list[BoundaryReason | None] = [None] * len(positions)
    for agent in range(len(positions)):
        if agent in static:
            reasons[agent] = BoundaryReason.STATIC_REJECTION
        elif agent in roots:
            reasons[agent] = BoundaryReason.RESERVATION_REJECTION
        elif proposed_actions[agent] != applied_actions[agent]:
            reasons[agent] = BoundaryReason.PIBT_INTERRUPTION
    return reasons


def _save_policy_rl(model: PolicyRLToken, twin, path: Path) -> None:
    checkpoint = model.checkpoint()
    checkpoint["twin_state_dict"] = twin.state_dict()
    torch.save(checkpoint, path)


def _close_token(
    opened: _OpenToken,
    end_tick: int,
    end_potential: float,
    next_state: CentralState,
    next_value: float,
    reason: BoundaryReason,
    episode_terminal: bool,
    gamma: float,
    potential_weight: float,
) -> TokenTransition:
    duration = end_tick - opened.start_tick
    assert duration > 0
    return TokenTransition(
        agent_id=opened.agent_id,
        start_tick=opened.start_tick,
        end_tick_exclusive=end_tick,
        duration=duration,
        local_hidden=opened.local_hidden,
        local_spatial=opened.local_spatial,
        central_state=opened.central_state,
        latent_mean=opened.latent_mean,
        latent_std=opened.latent_std,
        sampled_latent=opened.sampled_latent,
        old_log_prob=opened.old_log_prob,
        old_value=opened.old_value,
        tick_rewards=list(opened.tick_rewards),
        start_potential=opened.start_potential,
        end_potential=end_potential,
        token_reward=token_reward(
            opened.tick_rewards, opened.start_potential, end_potential,
            gamma, potential_weight,
        ),
        next_central_state=next_state,
        next_value=next_value,
        boundary_reason=reason,
        episode_terminal=episode_terminal,
    )


def _collect_policy_rl_rollout(payload: dict) -> dict:
    cfg = payload["cfg"]
    policy_cfg = cfg["policy_rl"]
    seed = int(payload["seed"])
    deterministic = bool(payload.get("deterministic", False))
    metrics_only = bool(payload.get("metrics_only", False))
    device = torch.device(str(payload.get("device", "cpu")))
    _configure_rollout_worker(seed)
    model, _ = load_policy_rl_checkpoint(
        str(payload["checkpoint"]), device,
        deployment=metrics_only, load_twin=False,
    )
    model.eval()

    from .pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
    from .pogema_data import _register_maps_once

    experiment, maps, scenario_index, scenario, num_agents = payload["job"]
    benchmark_root = Path(cfg["pogema"]["benchmark_root"])
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    _register_maps_once(registry, maps)
    steps = int(policy_cfg["rollout_steps"])
    radius = int(cfg["data"].get("patch_radius", 5))
    starts = scenario["agents_xy"][:num_agents]
    streams = scenario["targets_xy"][:num_agents]
    env = wrap_global_guidance(create_env_base(Environment(
        name="Environment", size=_map_size(maps[scenario["map_name"]]),
        map_name=scenario["map_name"], agents_xy=starts,
        targets_xy=[stream[0] for stream in streams],
        possible_targets_xy=sorted({tuple(point) for stream in streams for point in stream}),
        num_agents=num_agents, max_episode_steps=steps, obs_radius=radius,
        observation_type="POMAPF", collision_system="soft", on_target="restart",
        seed=int(scenario.get("seed", cfg["seed"])) + seed, with_animation=False,
    )))
    observations, _ = env.reset()
    grid = np.asarray(observations[0]["global_obstacles"], dtype=np.uint8)
    distance_fields = load_rollout_distance_fields(
        Path(payload["distance_fields"])
    )
    gamma = float(policy_cfg["gamma"])
    potential_weight = float(policy_cfg["potential_weight"])
    stop_threshold = float(policy_cfg.get("stop_threshold", 0.5))
    token_cap = int(model.policy_rl_config.token_cap)
    latent_dim = int(model.tokenizer_config.latent_dim)
    hidden_dim = int(model.tokenizer_config.hidden_dim)
    tuple_dim = hidden_dim + latent_dim + 8
    distance_limit = int(np.iinfo(np.int32).max)

    h = l = None
    active_latents = torch.zeros(num_agents, latent_dim, device=device)
    active_ages = torch.zeros(num_agents, dtype=torch.long, device=device)
    initialized = torch.zeros(num_agents, dtype=torch.bool, device=device)
    pending_reason: list[BoundaryReason | None] = [None] * num_agents
    opened: list[_OpenToken | None] = [None] * num_agents
    transitions: list[TokenTransition] = []
    metric_token_starts = [-1] * num_agents
    metric_durations: list[int] = []
    metric_counts = {reason.value: 0 for reason in BoundaryReason}
    task_start_ticks = [0] * num_agents
    discounted_completions = torch.zeros(num_agents, dtype=torch.float64)
    total_completions = 0.0
    sampled_action_changes = torch.zeros((), dtype=torch.long, device=device)
    sampled_action_total = 0
    executed_steps = 0

    def distance_at(position: tuple[int, int], goal: tuple[int, int]) -> float | None:
        value = int(_cached_distance_field(distance_fields, grid, goal)[position])
        return None if value >= distance_limit else float(value)

    for tick in range(steps):
        positions = [tuple(int(value) for value in obs["global_xy"]) for obs in observations]
        goals = [tuple(int(value) for value in obs["global_target_xy"]) for obs in observations]
        frames_np = _decoder_rl_agent_frames_vectorized(
            grid, positions, goals, radius, distance_fields,
        )
        frames = torch.from_numpy(frames_np).to(device)
        with torch.no_grad():
            h, l, policy_spatial, decoder_spatial = model.advance_context(
                frames[:, :1], frames[:, 1:2], frames[:, 2:3], h, l,
            )
            termination = model.termination_logits(
                h, active_latents, active_ages.to(h.dtype) / float(token_cap),
            )
            natural = initialized & (torch.sigmoid(termination) > stop_threshold)
            capped = initialized & (active_ages >= token_cap)
            pending_mask = torch.tensor(
                [reason is not None for reason in pending_reason],
                dtype=torch.bool, device=device,
            )
            boundary_rows = torch.nonzero(
                ~initialized | pending_mask | natural | capped,
            ).squeeze(-1)
            boundary_agents = boundary_rows.cpu().tolist()
            if boundary_agents:
                capped_cpu = capped.index_select(0, boundary_rows).cpu().tolist()
                local_h = h.index_select(0, boundary_rows)
                local_spatial = policy_spatial.index_select(0, boundary_rows)
                if metrics_only:
                    latent = model.issue_latent(local_h, local_spatial)
                    for row, agent in enumerate(boundary_agents):
                        if metric_token_starts[agent] >= 0:
                            metric_durations.append(tick - metric_token_starts[agent])
                            reason = pending_reason[agent]
                            if reason is None:
                                reason = (
                                    BoundaryReason.TOKEN_CAP if capped_cpu[row]
                                    else BoundaryReason.NATURAL_STOP
                                )
                            metric_counts[reason.value] += 1
                        metric_token_starts[agent] = tick
                else:
                    boundary_latents, boundary_ages, boundary_initialized = _preissuance_snapshot(
                        active_latents, active_ages, initialized, boundary_rows,
                    )
                    central_batch = _central_state_batch(
                        boundary_rows, h, boundary_latents, boundary_ages,
                        boundary_initialized, pending_reason,
                        positions, goals, grid.shape, tick, steps, token_cap,
                    )
                    values = model.policy_value(
                        central_batch.focal_hidden,
                        central_batch.agent_tuples,
                        central_batch.mask,
                        central_batch.remaining_time,
                    )
                    states = central_batch.to_states()
                    values_cpu = values.detach().cpu().tolist()
                    mean, std = model.issue_latent_stats(local_h, local_spatial)
                    latent = mean if deterministic else mean + std * torch.randn_like(std)
                    old_log_probs = gaussian_log_prob(latent, mean, std)
                    if not deterministic:
                        boundary_decoder_spatial = decoder_spatial.index_select(0, boundary_rows)
                        boundary_l = l.index_select(0, boundary_rows)
                        sampled_first = model.decode(
                            boundary_decoder_spatial, latent, boundary_l,
                        ).argmax(-1)
                        mean_first = model.decode(
                            boundary_decoder_spatial, mean, boundary_l,
                        ).argmax(-1)
                        sampled_action_changes += (sampled_first != mean_first).sum()
                        sampled_action_total += len(boundary_agents)

                    local_h_cpu = local_h.cpu()
                    local_spatial_cpu = local_spatial.cpu()
                    mean_cpu = mean.cpu()
                    std_cpu = std.cpu()
                    latent_cpu = latent.cpu()
                    old_log_probs_cpu = old_log_probs.cpu().tolist()
                    for row, agent in enumerate(boundary_agents):
                        state = states[row]
                        value = float(values_cpu[row])
                        previous = opened[agent]
                        if previous is not None:
                            reason = pending_reason[agent]
                            if reason is None:
                                reason = (
                                    BoundaryReason.TOKEN_CAP if capped_cpu[row]
                                    else BoundaryReason.NATURAL_STOP
                                )
                            end_phi = boundary_potential(
                                distance_at(positions[agent], goals[agent]), *grid.shape,
                            )
                            transitions.append(_close_token(
                                previous, tick, end_phi, state, value, reason, False,
                                gamma, potential_weight,
                            ))
                        start_phi = boundary_potential(
                            distance_at(positions[agent], goals[agent]), *grid.shape,
                        )
                        opened[agent] = _OpenToken(
                            agent, tick, local_h_cpu[row], local_spatial_cpu[row], state,
                            mean_cpu[row], std_cpu[row], latent_cpu[row],
                            float(old_log_probs_cpu[row]),
                            value, start_phi, [],
                        )
                active_latents.index_copy_(0, boundary_rows, latent)
                active_ages.index_fill_(0, boundary_rows, 0)
                initialized.index_fill_(0, boundary_rows, True)
                for agent in boundary_agents:
                    pending_reason[agent] = None

            sampled_logits = model.decode(decoder_spatial, active_latents, l)
            proposed = sampled_logits.argmax(-1)

        proposed_actions = [int(action) for action in proposed.tolist()]
        environment_actions, _ = _decoder_rl_reservation_pibt_actions(
            grid, distance_fields, positions, goals, proposed_actions,
            task_start_ticks, tick,
        )
        safety_reasons = _proposal_boundary_reasons(
            grid, positions, proposed_actions, environment_actions,
            task_start_ticks, tick,
        )
        next_observations, rewards, terminated, truncated, _ = env.step(environment_actions)
        executed_steps = tick + 1
        next_goals = [
            tuple(int(value) for value in obs["global_target_xy"])
            for obs in next_observations
        ]
        for agent in range(num_agents):
            completion = float(float(rewards[agent]) > 0.0)
            total_completions += completion
            if not metrics_only:
                assert opened[agent] is not None
                opened[agent].tick_rewards.append(completion)
            discounted_completions[agent] += (gamma ** tick) * completion
            if completion > 0.0 or next_goals[agent] != goals[agent]:
                pending_reason[agent] = BoundaryReason.TASK_CHANGE
                task_start_ticks[agent] = tick + 1
            elif safety_reasons[agent] is not None:
                pending_reason[agent] = safety_reasons[agent]
        active_ages += 1
        h = h.detach()
        l = l.detach()
        observations = next_observations
        if all(bool(a or b) for a, b in zip(terminated, truncated)):
            break

    time_limit = executed_steps == steps
    terminal_reason = (
        BoundaryReason.TIME_LIMIT_TERMINAL if time_limit
        else BoundaryReason.EPISODE_TERMINAL
    )
    if metrics_only:
        for start in metric_token_starts:
            metric_durations.append(executed_steps - start)
        metric_counts[terminal_reason.value] += num_agents
        counts = metric_counts
        mean_duration = float(np.mean(metric_durations))
    else:
        absorbing = _absorbing_state(hidden_dim, tuple_dim)
        for agent, current in enumerate(opened):
            assert current is not None
            transitions.append(_close_token(
                current, executed_steps, 0.0, absorbing, 0.0, terminal_reason, True,
                gamma, potential_weight,
            ))
        assert_token_coverage(transitions, num_agents, executed_steps)
        counts = {reason.value: 0 for reason in BoundaryReason}
        for transition in transitions:
            counts[transition.boundary_reason.value] += 1
        mean_duration = float(np.mean([
            transition.duration for transition in transitions
        ]))
    result = {
        "executed_steps": executed_steps,
        "num_agents": num_agents,
        "discounted_completion_return": float(discounted_completions.mean()),
        "throughput": total_completions / max(executed_steps, 1),
        "mean_duration": mean_duration,
        "sampled_mean_action_change": (
            int(sampled_action_changes.cpu()) / max(sampled_action_total, 1)
        ),
        "boundary_counts": counts,
    }
    if not metrics_only:
        result["transitions"] = transitions
    return result


def _policy_rl_rollout_job(payload: dict) -> dict:
    device = torch.device(str(payload.get("device", "cpu")))
    metrics_only = bool(payload.get("metrics_only", False))
    if metrics_only and device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    result = _collect_policy_rl_rollout(payload)
    if metrics_only and device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return result


def _pad_central_states(states: list[CentralState]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_agents = max(int(state.hidden.shape[0]) for state in states)
    hidden_dim = int(states[0].hidden.shape[-1])
    latent_dim = int(states[0].active_latents.shape[-1])
    tuple_dim = hidden_dim + latent_dim + 8
    tuples = torch.zeros(len(states), max_agents, tuple_dim)
    mask = torch.zeros(len(states), max_agents, dtype=torch.bool)
    for row, state in enumerate(states):
        count = int(state.hidden.shape[0])
        focal_flag = torch.zeros(count)
        focal_flag[state.focal_index] = 1.0
        relative_position = (
            state.normalized_position
            - state.normalized_position[state.focal_index]
        )
        tuples[row, :count] = torch.cat((
            state.hidden,
            state.active_latents,
            state.normalized_age[:, None],
            relative_position,
            state.relative_goal,
            torch.stack((state.active, state.interrupted, focal_flag), -1),
        ), -1)
        mask[row, :count] = True
    remaining = torch.tensor([state.remaining_time for state in states])
    return tuples, mask, remaining


class PolicyRLPPOTrainer(PPOTrainerBase):
    def __init__(
        self,
        model: PolicyRLToken,
        reference: PolicyRLToken,
        config: dict,
        device: torch.device,
    ):
        self.model = model
        self.reference = reference.eval()
        self.config = config
        self.device = device
        self.beta = float(config["reference_kl_initial_beta"])
        self.actor_parameters = [
            *model.policy_planner.parameters(), *model.latent_head.parameters(),
        ]
        self.std_parameters = list(model.latent_std_head.parameters())
        self.critic_parameters = [
            *model.policy_critic_tuple.parameters(), *model.policy_value_head.parameters(),
        ]
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in [
            *self.actor_parameters, *self.std_parameters, *self.critic_parameters,
        ]:
            parameter.requires_grad_(True)
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.AdamW(
            self.actor_parameters, lr=float(config["actor_learning_rate"]),
        )
        self.std_optimizer = torch.optim.AdamW(
            self.std_parameters, lr=float(config["std_learning_rate"]),
        )
        self.critic_optimizer = torch.optim.AdamW(
            self.critic_parameters, lr=float(config["critic_learning_rate"]),
        )

    def update(self, transitions: list[TokenTransition], seed: int) -> dict[str, float]:
        returns = torch.tensor([transition.return_target for transition in transitions])
        raw_advantages = torch.tensor([
            transition.advantage for transition in transitions
        ])
        advantages = self.normalize_advantages(raw_advantages)
        old_log_prob = torch.tensor([transition.old_log_prob for transition in transitions])
        central_states = [transition.central_state for transition in transitions]
        sample_count = len(transitions)
        minibatch = int(self.config.get("ppo_minibatch_size", sample_count))
        generator = torch.Generator().manual_seed(int(seed))
        totals = {
            "actor_loss": 0.0, "critic_loss": 0.0, "joint_kl": 0.0,
            "approx_kl": 0.0, "clip_fraction": 0.0, "std_anchor": 0.0,
            "updates": 0.0,
            "advantage_variance": float(raw_advantages.var(unbiased=False)),
        }
        self.model.eval()
        for indices in self.minibatches(
            sample_count, minibatch, int(self.config["ppo_epochs"]),
            generator, torch.device("cpu"),
        ):
            state_indices = indices.tolist()
            local_h = torch.stack([
                transitions[index].local_hidden for index in state_indices
            ]).to(self.device)
            local_spatial = torch.stack([
                transitions[index].local_spatial for index in state_indices
            ]).to(self.device)
            sampled_mb = torch.stack([
                transitions[index].sampled_latent for index in state_indices
            ]).to(self.device)
            old_log_prob_mb = old_log_prob.index_select(0, indices).to(self.device)
            advantages_mb = advantages.index_select(0, indices).to(self.device)
            mean, std = self.model.issue_latent_stats(local_h, local_spatial)
            with torch.no_grad():
                reference_mean, reference_std = self.reference.issue_latent_stats(
                    local_h, local_spatial,
                )
            new_log_prob = gaussian_log_prob(
                sampled_mb, mean, std,
            )
            actor_loss, approx_kl, clip_fraction = self.clipped_policy_loss(
                new_log_prob, old_log_prob_mb, advantages_mb,
                float(self.config["ppo_clip_ratio"]),
            )
            joint_kl = joint_gaussian_kl(
                mean, std, reference_mean, reference_std,
            ).mean()
            initial_std = float(self.model.policy_rl_config.latent_std_init)
            std_anchor = (torch.log(std) - math.log(initial_std)).square().mean()
            actor_objective = (
                actor_loss + self.beta * joint_kl
                + float(self.config["std_anchor_weight"]) * std_anchor
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.std_optimizer.zero_grad(set_to_none=True)
            actor_objective.backward()
            torch.nn.utils.clip_grad_norm_(
                [*self.actor_parameters, *self.std_parameters],
                float(self.config["max_grad_norm"]),
            )
            self.actor_optimizer.step()
            self.std_optimizer.step()

            central_tuples, central_mask, remaining = _pad_central_states([
                central_states[index] for index in state_indices
            ])
            central_tuples = central_tuples.to(self.device)
            central_mask = central_mask.to(self.device)
            remaining = remaining.to(self.device)
            returns_mb = returns.index_select(0, indices).to(self.device)
            values = self.model.policy_value(
                local_h.detach(), central_tuples, central_mask, remaining,
            )
            critic_loss = F.huber_loss(values, returns_mb)
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.critic_parameters, float(self.config["max_grad_norm"]),
            )
            self.critic_optimizer.step()
            totals["actor_loss"] += float(actor_loss.detach())
            totals["critic_loss"] += float(critic_loss.detach())
            totals["joint_kl"] += float(joint_kl.detach())
            totals["approx_kl"] += float(approx_kl.detach())
            totals["clip_fraction"] += float(clip_fraction.detach())
            totals["std_anchor"] += float(std_anchor.detach())
            totals["updates"] += 1.0
        updates = totals["updates"]
        for key in totals:
            if key not in {"updates", "advantage_variance"}:
                totals[key] /= updates
        prediction_chunks = []
        std_chunks = []
        reference_kl_sum = 0.0
        reference_kl_count = 0
        with torch.no_grad():
            for start in range(0, sample_count, minibatch):
                stop = min(start + minibatch, sample_count)
                diagnostic_transitions = transitions[start:stop]
                local_h = torch.stack([
                    transition.local_hidden for transition in diagnostic_transitions
                ]).to(self.device)
                local_spatial = torch.stack([
                    transition.local_spatial for transition in diagnostic_transitions
                ]).to(self.device)
                central_tuples, central_mask, remaining = _pad_central_states(
                    central_states[start:stop]
                )
                predicted = self.model.policy_value(
                    local_h, central_tuples.to(self.device),
                    central_mask.to(self.device), remaining.to(self.device),
                )
                current_mean, std_values = self.model.issue_latent_stats(
                    local_h, local_spatial,
                )
                reference_mean, reference_std = self.reference.issue_latent_stats(
                    local_h, local_spatial,
                )
                reference_kl = joint_gaussian_kl(
                    current_mean, std_values, reference_mean, reference_std,
                )
                reference_kl_sum += float(reference_kl.sum())
                reference_kl_count += int(reference_kl.numel())
                prediction_chunks.append(predicted.cpu())
                std_chunks.append(std_values.cpu().reshape(-1))
        predicted = torch.cat(prediction_chunks)
        all_std = torch.cat(std_chunks)
        variance = returns.var(unbiased=False)
        totals["critic_explained_variance"] = float(
            1.0 - (returns - predicted).var(unbiased=False) / variance
        ) if float(variance) > 0.0 else 0.0
        cfg = self.model.policy_rl_config
        span = cfg.latent_std_max - cfg.latent_std_min
        totals["std_mean"] = float(all_std.mean())
        totals["std_p95"] = float(torch.quantile(all_std, 0.95))
        totals["std_min_saturation"] = float(
            (all_std <= cfg.latent_std_min + 0.01 * span).float().mean()
        )
        totals["std_max_saturation"] = float(
            (all_std >= cfg.latent_std_max - 0.01 * span).float().mean()
        )
        totals["joint_kl"] = reference_kl_sum / max(reference_kl_count, 1)
        target = float(self.config["reference_joint_kl_target"])
        if totals["joint_kl"] > 1.5 * target:
            self.beta *= 2.0
        elif totals["joint_kl"] < (2.0 / 3.0) * target:
            self.beta *= 0.5
        totals["kl_beta"] = self.beta
        return totals


def _attach_returns(
    rollout_results: list[dict], cfg: dict,
) -> list[TokenTransition]:
    flat: list[TokenTransition] = []
    gamma = float(cfg["gamma"])
    for result in rollout_results:
        by_agent: dict[int, list[TokenTransition]] = {}
        for transition in result["transitions"]:
            by_agent.setdefault(transition.agent_id, []).append(transition)
        for sequence in by_agent.values():
            sequence.sort(key=lambda transition: transition.start_tick)
            returns, advantages = duration_limited_returns(
                sequence, gamma, int(cfg["n_step_tokens"]), int(cfg["n_step_max_ticks"]),
            )
            for transition, value, advantage in zip(sequence, returns, advantages):
                transition.return_target = float(value)
                transition.advantage = float(advantage)
                flat.append(transition)
    return flat


def _summarize_policy_rollouts(rollouts: list[dict]) -> dict:
    boundary_counts = {reason.value: 0 for reason in BoundaryReason}
    for result in rollouts:
        for reason, count in result["boundary_counts"].items():
            boundary_counts[reason] += count
    return {
        "mean_token_duration": float(np.mean([
            result["mean_duration"] for result in rollouts
        ])),
        "train_individual_discounted_return": float(np.mean([
            result["discounted_completion_return"] for result in rollouts
        ])),
        "train_team_throughput": float(np.mean([
            result["throughput"] for result in rollouts
        ])),
        "sampled_mean_action_change": float(np.mean([
            result["sampled_mean_action_change"] for result in rollouts
        ])),
        "boundary_counts": boundary_counts,
    }


def _collect_jobs(
    payloads: list[dict], pool: ProcessPoolExecutor | None, description: str,
) -> list[dict]:
    if pool is None:
        return [
            _policy_rl_rollout_job(payload)
            for payload in tqdm(
                payloads, total=len(payloads), desc=description,
                unit="job", leave=True, dynamic_ncols=True,
            )
        ]
    return list(tqdm(
        pool.map(_policy_rl_rollout_job, payloads), total=len(payloads),
        desc=description, unit="job", leave=True, dynamic_ncols=True,
    ))


def train_policy_rl(
    config: dict, run_dir: Path, device: torch.device, seed: int,
) -> tuple[Path, dict]:
    policy_cfg = config["policy_rl"]
    models_dir = run_dir / "models"
    metrics_dir = run_dir / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    init_path = models_dir / "online_dual_policy_rl_init.pt"
    best_path = models_dir / "online_dual_policy_rl_best.pt"
    latest_path = models_dir / "online_dual_policy_rl_latest.pt"
    std_config = PolicyRLConfig(
        latent_std_min=float(policy_cfg["latent_std_min"]),
        latent_std_init=float(policy_cfg["latent_std_init"]),
        latent_std_max=float(policy_cfg["latent_std_max"]),
        token_cap=int(policy_cfg["token_cap"]),
    )
    if not init_path.exists():
        migrate_policy_rl_source(
            str(Path(policy_cfg["source_checkpoint"])), str(init_path), std_config, device,
        )
    model, twin = load_policy_rl_checkpoint(str(init_path), device)
    reference, _ = load_policy_rl_checkpoint(
        str(init_path), device, load_twin=False,
    )
    trainer = PolicyRLPPOTrainer(model, reference, policy_cfg, device)
    _save_policy_rl(model, twin, latest_path)
    _save_policy_rl(model, twin, best_path)

    from .evaluation import _native_jobs

    agent_counts = policy_cfg["rollout_agent_counts"]
    jobs_per_iteration = int(policy_cfg["rollout_jobs_per_iteration"])
    candidates = list(_native_jobs(
        config, start_offset=0,
        count=int(policy_cfg.get("scenario_pool", config["data"]["train_episodes"])),
        agent_counts=agent_counts,
    ))
    validation_count = int(policy_cfg["validation_jobs"])
    validation_candidates = list(_native_jobs(
        config, tail=int(policy_cfg.get(
            "validation_scenario_pool", config["data"]["val_episodes"],
        )), agent_counts=agent_counts,
    ))
    validation_jobs = _sample_distinct_scenario_jobs(
        validation_candidates, validation_count, seed + 90_000_000,
    )
    distance_cache = preprocess_rollout_distance_fields(
        [*candidates, *validation_jobs], run_dir / "cache" / "distance_fields",
        int(config["data"].get("patch_radius", 5)),
    )
    workers = min(int(policy_cfg.get("rollout_workers", jobs_per_iteration)), jobs_per_iteration)
    rollout_device = str(policy_cfg.get("rollout_device", "cpu"))
    history = []
    best_score = -math.inf
    stale = 0
    pool_context = (
        ProcessPoolExecutor(max_workers=workers)
        if workers > 1 else nullcontext(None)
    )
    with tempfile.TemporaryDirectory(prefix="token_lmapf_policy_rl_") as temporary, pool_context as pool:
        snapshot = Path(temporary) / "rollout.pt"
        for iteration in range(1, int(policy_cfg["iterations"]) + 1):
            iteration_seed = seed + iteration * 100_000
            jobs = _sample_distinct_scenario_jobs(
                candidates, jobs_per_iteration, iteration_seed,
            )
            _save_policy_rl(model, twin, snapshot)
            payloads = [{
                "cfg": config, "checkpoint": str(snapshot), "job": job,
                "seed": iteration_seed + index, "device": rollout_device,
                "deterministic": False,
                "distance_fields": str(distance_cache[_rollout_map_key(
                    job, int(config["data"].get("patch_radius", 5)),
                )]),
            } for index, job in enumerate(jobs)]
            rollouts = _collect_jobs(payloads, pool, f"policy RL {iteration}")
            transitions = _attach_returns(rollouts, policy_cfg)
            update = trainer.update(transitions, iteration_seed + 17)
            transition_count = len(transitions)
            train_metrics = _summarize_policy_rollouts(rollouts)
            del payloads, transitions, rollouts
            gc.collect()


            _save_policy_rl(model, twin, latest_path)
            validation_payloads = [{
                "cfg": config, "checkpoint": str(latest_path), "job": job,
                "seed": seed + 90_000_000 + index, "device": rollout_device,
                "deterministic": True,
                "metrics_only": True,
                "distance_fields": str(distance_cache[_rollout_map_key(
                    job, int(config["data"].get("patch_radius", 5)),
                )]),
            } for index, job in enumerate(validation_jobs)]
            validation = _collect_jobs(
                validation_payloads, pool, f"policy validation {iteration}",
            )
            validation_score = float(np.mean([
                result["discounted_completion_return"] for result in validation
            ]))
            del validation, validation_payloads
            row = {
                "iteration": iteration,
                "transitions": transition_count,
                "validation_individual_discounted_return": validation_score,
                **train_metrics,
                **update,
            }
            history.append(row)
            print(json.dumps({"stage": "policy_rl", **row}))
            if validation_score > best_score + float(policy_cfg["min_delta"]):
                best_score = validation_score
                stale = 0
                _save_policy_rl(model, twin, best_path)
            else:
                stale += 1
            if stale >= int(policy_cfg["patience"]):
                break
    result = {
        "history": history,
        "best_validation_individual_discounted_return": best_score,
        "completed_iterations": len(history),
    }
    (metrics_dir / "policy_rl.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return best_path, result
