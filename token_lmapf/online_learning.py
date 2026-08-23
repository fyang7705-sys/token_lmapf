"""Online-dual training with decoder RL and policy imitation.

Decoder RL uses policy latents in the real environment, dense progress shaping,
and frozen-tokenizer re-encoding rewards at token boundaries. Policy IL
separately collects live controller anchors and labels short RHCR branches.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .constants import ACTION_TO_DELTA, NUM_ACTIONS, WAIT, action_from_positions, apply_action
from .coordination import ActiveToken, PlanningTransaction
from .data import _boundary
from .dynamic_models import (
    OnlineDualToken, gaussian_kl_expert_to_policy, load_dynamic_policy,
    load_dynamic_tokenizer, load_online_dual,
)
from .geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch
from .reservation import ReservationTable
from .training import seed_everything

# Parameter prefixes for decoder RL and policy IL. The policy visual encoder
# belongs to the coordinator; the decoder visual encoder remains part of the
# frozen low-level execution interface.
LOW_LEVEL = (
    "gru_l.", "latent_decoder.",
)
HIGH_LEVEL = (
    "policy_backbone.", "gru_h.", "latent_mean_head.", "latent_logstd_head.",
    "policy_termination_head.",
)


def _two_cnn_checkpoint_path(models_dir: Path, method: str) -> Path:
    """Checkpoint namespace for direct RHCR action imitation."""
    return models_dir / f"online_dual_action_il_{method}.pt"


def _load_two_cnn_or_none(path: Path, device: torch.device):
    """Load a two-CNN checkpoint; legacy checkpoints are intentionally skipped."""
    try:
        return load_online_dual(str(path.resolve()), device)
    except ValueError as exc:
        if "online_dual_two_cnn_gaussian checkpoint" in str(exc):
            return None
        raise


def _save_system(system, twin, path: Path) -> None:
    """Persist the system checkpoint plus the frozen twin's weights.

    load_online_dual rebuilds the twin from the embedded config alone; its
    weights would be random unless the checkpoint
    carries them explicitly.
    """
    ckpt = system.checkpoint()
    ckpt["twin_state_dict"] = twin.state_dict()
    torch.save(ckpt, path)


def _freeze_policy_il(system: torch.nn.Module, freeze_termination: bool = False) -> None:
    """Train the high-level visual encoder, latent, and termination branch."""
    for name, param in system.named_parameters():
        if name.startswith("decoder_backbone."):
            param.requires_grad_(False)
            continue
        param.requires_grad_(
            name.startswith(HIGH_LEVEL)
            and not (freeze_termination and name.startswith("policy_termination_head"))
        )


def _freeze_decoder_rl(system: torch.nn.Module, trainable: str = "decoder") -> list[torch.nn.Parameter]:
    """Freeze policy branch/backbones; expose decoder-side RL parameters."""
    aliases = {
        "action_head": ("latent_decoder.action_head.",),
        "critic": ("centralized_value_head.",),
        "decoder": LOW_LEVEL + ("centralized_value_head.",),
        "low": LOW_LEVEL + ("centralized_value_head.",),
        "gru_l_decoder": LOW_LEVEL + ("centralized_value_head.",),
        "actor_critic": LOW_LEVEL + ("centralized_value_head.",),
    }
    prefixes = aliases.get(trainable)
    if prefixes is None:
        raise ValueError(
            f"unsupported decoder_rl.trainable={trainable!r}; "
            "expected 'decoder', 'low', 'gru_l_decoder', 'actor_critic', 'critic', or 'action_head'"
        )
    params: list[torch.nn.Parameter] = []
    for name, param in system.named_parameters():
        enable = name.startswith(prefixes)
        param.requires_grad_(enable)
        if enable:
            params.append(param)
    return params


def _decoder_rl_parameter_groups(
    system: torch.nn.Module, trainable: str,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Return disjoint actor/critic parameter groups for decoder MAPPO."""
    selected = _freeze_decoder_rl(system, trainable)
    selected_ids = {id(parameter) for parameter in selected}
    actor: list[torch.nn.Parameter] = []
    critic: list[torch.nn.Parameter] = []
    for name, parameter in system.named_parameters():
        if id(parameter) not in selected_ids:
            continue
        if name.startswith("centralized_value_head."):
            critic.append(parameter)
        else:
            actor.append(parameter)
    if len(actor) + len(critic) != len(selected):
        raise RuntimeError("decoder RL parameter partition omitted trainable parameters")
    return actor, critic


def _decoder_rl_execution_reward_terms(
    grid: np.ndarray,
    distance_fields: dict[tuple[int, int], np.ndarray],
    positions: list[tuple[int, int]],
    goals: list[tuple[int, int]],
    actions: torch.Tensor,
    next_positions: list[tuple[int, int]],
    env_rewards,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure execution outcomes after env.step, under the pre-step goal."""
    progress = np.zeros(len(positions), dtype=np.float32)
    invalid_static = np.zeros(len(positions), dtype=np.bool_)
    dynamic_blocked = np.zeros(len(positions), dtype=np.bool_)
    completed = np.asarray(env_rewards, dtype=np.float32) > 0
    limit = int(np.iinfo(np.int32).max)
    actions_list = actions.detach().cpu().tolist()
    for agent, action in enumerate(actions_list):
        intended = apply_action(positions[agent], int(action))
        inside = 0 <= intended[0] < grid.shape[0] and 0 <= intended[1] < grid.shape[1]
        static_valid = inside and int(grid[intended]) == 0
        invalid_static[agent] = not static_valid
        dynamic_blocked[agent] = (
            int(action) != 0
            and static_valid
            and tuple(next_positions[agent]) != intended
        )
        field = _cached_distance_field(distance_fields, grid, goals[agent])
        before = int(field[positions[agent]])
        after = int(field[next_positions[agent]])
        if before < limit and after < limit:
            progress[agent] = float(np.clip(before - after, -1, 1))
    device = actions.device
    return (
        torch.from_numpy(progress).to(device),
        torch.from_numpy(invalid_static).to(device),
        torch.from_numpy(dynamic_blocked).to(device),
        torch.from_numpy(completed).to(device),
    )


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


def _decoder_rl_new_token_mask(
    initialized: torch.Tensor,
    active_ages: torch.Tensor,
    termination_logits: torch.Tensor,
    stop_threshold: float,
    max_token_len: int,
) -> torch.Tensor:
    """Issue policy latents initially and renew them on stop or the safety cap."""
    expired = (
        (torch.sigmoid(termination_logits) > float(stop_threshold))
        | (active_ages >= int(max_token_len))
    )
    return ~initialized | expired


def _decoder_rl_latent_reencoding_kl(
    twin,
    contexts: torch.Tensor,
    action_chunks: list[list[int]],
    policy_means: torch.Tensor,
    policy_logstds: torch.Tensor,
) -> torch.Tensor:
    """Return KL(q(realized actions) || p(policy at token issuance))."""
    if not action_chunks or len(action_chunks) != int(contexts.shape[0]):
        raise ValueError("latent re-encoding requires one non-empty action chunk per context")
    lengths = torch.tensor(
        [len(chunk) for chunk in action_chunks], device=contexts.device, dtype=torch.long,
    )
    if bool((lengths <= 0).any()):
        raise ValueError("latent re-encoding does not accept empty segments")
    max_length = int(lengths.max())
    if max_length > int(twin.config.max_len):
        raise ValueError(
            f"real action segment length {max_length} exceeds tokenizer max_len={twin.config.max_len}"
        )
    actions = torch.full(
        (len(action_chunks), max_length), WAIT,
        device=contexts.device, dtype=torch.long,
    )
    for row, chunk in enumerate(action_chunks):
        actions[row, : len(chunk)] = torch.tensor(
            chunk, device=contexts.device, dtype=torch.long,
        )
    with torch.no_grad():
        posterior_mean, posterior_logvar = twin.cvae_encoder(contexts, actions, lengths)
    return gaussian_kl_expert_to_policy(
        posterior_mean, posterior_logvar, policy_means, policy_logstds,
    ).sum(-1)


def _decoder_rl_segment_reward(
    goal_completions: torch.Tensor,
    progress_delta: torch.Tensor,
    invalid_static: torch.Tensor,
    dynamic_blocked: torch.Tensor,
    latent_kl: torch.Tensor,
    *,
    goal_weight: float,
    progress_weight: float,
    invalid_penalty: float,
    dynamic_block_penalty: float,
    latent_consistency_weight: float,
) -> torch.Tensor:
    """Return the terminal reward for independently completed token segments."""
    return (
        float(goal_weight) * goal_completions
        + float(progress_weight) * progress_delta
        - float(invalid_penalty) * invalid_static
        - float(dynamic_block_penalty) * dynamic_blocked
        - float(latent_consistency_weight) * latent_kl
    )


def _decoder_rl_tick_progress_reward(
    progress: torch.Tensor, tick_progress_weight: float,
) -> torch.Tensor:
    """Small dense shaping reward; ``progress`` is already clipped per tick."""
    return float(tick_progress_weight) * progress


def _decoder_rl_finish_progress_interval(
    accumulated: float,
    entry_distance: float | None,
    end_distance: float | None,
) -> float:
    """Close one same-goal interval without comparing different goals."""
    if entry_distance is None or end_distance is None:
        return float(accumulated)
    return float(accumulated) + float(entry_distance) - float(end_distance)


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


def _ppo_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    old_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fixed rollout advantages/returns before PPO optimization."""
    next_value = torch.zeros_like(old_values[-1])
    advantage = torch.zeros_like(next_value)
    advantages = []
    returns = []
    for tick in reversed(range(rewards.shape[0])):
        not_done = (~dones[tick]).float()
        delta = rewards[tick] + float(gamma) * next_value * not_done - old_values[tick]
        advantage = delta + float(gamma) * float(gae_lambda) * not_done * advantage
        advantages.append(advantage)
        returns.append(advantage + old_values[tick])
        next_value = old_values[tick]
    advantages.reverse()
    returns.reverse()
    return torch.stack(advantages), torch.stack(returns)


def _ppo_clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PPO clipped surrogate plus diagnostic approximate KL and clip fraction."""
    log_ratio = (new_log_probs - old_log_probs).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - float(clip_ratio), 1.0 + float(clip_ratio))
    loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    approx_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_fraction = ((ratio - 1.0).abs() > float(clip_ratio)).float().mean()
    return loss, approx_kl, clip_fraction


def _precompute_distance_fields(
    grid: np.ndarray,
    target_streams,
) -> dict[tuple[int, int], np.ndarray]:
    """Build each full-map guidance field once for one static rollout map."""
    targets = {
        tuple(int(value) for value in target)
        for stream in target_streams
        for target in stream
    }
    return {target: distance_field(grid, target) for target in sorted(targets)}


def _cached_distance_field(
    fields: dict[tuple[int, int], np.ndarray],
    grid: np.ndarray,
    target: tuple[int, int],
) -> np.ndarray:
    """Read precomputed guidance, with a safe fallback for an unseen target."""
    field = fields.get(target)
    if field is None:
        field = distance_field(grid, target)
        fields[target] = field
    return field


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


def _sample_balanced_scenario_jobs(
    candidates: list[tuple], job_count: int, seed: int,
) -> list[tuple]:
    """Select distinct scenarios with near-equal agent-density counts."""
    rng = np.random.default_rng(int(seed))
    by_density: dict[int, list[tuple]] = {}
    for job in candidates:
        by_density.setdefault(int(job[4]), []).append(job)
    densities = sorted(by_density)
    if not densities:
        return []
    for density in densities:
        rng.shuffle(by_density[density])
    base, remainder = divmod(int(job_count), len(densities))
    targets = {
        density: base + int(index < remainder)
        for index, density in enumerate(densities)
    }
    selected: list[tuple] = []
    selected_scenarios: set[tuple[str, int]] = set()
    for density in densities:
        for job in by_density[density]:
            scenario_key = (str(job[0]), int(job[2]))
            if scenario_key in selected_scenarios:
                continue
            selected.append(job)
            selected_scenarios.add(scenario_key)
            if sum(int(item[4]) == density for item in selected) >= targets[density]:
                break
    if len(selected) < int(job_count):
        remaining = [
            job for job in candidates
            if (str(job[0]), int(job[2])) not in selected_scenarios
        ]
        rng.shuffle(remaining)
        selected.extend(remaining[: int(job_count) - len(selected)])
    if len(selected) != int(job_count):
        raise ValueError(
            f"could not select {job_count} distinct balanced policy-IL jobs; got {len(selected)}"
        )
    return selected


def _decoder_rl_rollout_job(payload: dict) -> dict:
    """CPU worker: collect one real-environment trajectory from an epoch snapshot."""
    cfg = payload["cfg"]
    seed = int(payload["seed"])
    device = torch.device(str(payload.get("device", "cpu")))
    # if device.type != "cpu":
    #     raise ValueError("decoder_rl.rollout_device currently supports only 'cpu'")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # The single-worker path may execute in a parent process where the
        # inter-op pool was already initialized.
        pass
    seed_everything(seed)
    latent_generator = torch.Generator(device=device).manual_seed(seed + 17_171)
    system, twin = load_online_dual(str(payload["checkpoint"]), device)
    system.eval(); twin.eval()

    from .pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
    from .pogema_data import _register_maps_once

    decoder_cfg = cfg.get("decoder_rl", {}) or {}
    max_token_len = int(decoder_cfg.get("max_token_len", system.tokenizer_config.max_len))
    if max_token_len > int(system.tokenizer_config.max_len):
        raise ValueError(
            f"decoder_rl.max_token_len={max_token_len} exceeds tokenizer max_len={system.tokenizer_config.max_len}"
        )
    stop_threshold = float(decoder_cfg.get("stop_threshold", 0.5))
    goal_weight = float(decoder_cfg.get("goal_completion_weight", 1.0))
    progress_weight = float(decoder_cfg.get("progress_weight", 1.0))
    tick_progress_weight = float(decoder_cfg.get("tick_progress_weight", 0.01))
    invalid_penalty = float(decoder_cfg.get("invalid_static_penalty", 1.0))
    dynamic_block_penalty = float(decoder_cfg.get("dynamic_block_penalty", 0.25))
    latent_consistency_weight = float(decoder_cfg.get("latent_consistency_weight", 0.1))
    collision_handling = str(decoder_cfg.get("collision_handling", "soft_collision"))
    if collision_handling not in {"soft_collision", "reservation_pibt"}:
        raise ValueError(
            "decoder_rl.collision_handling must be 'soft_collision' or 'reservation_pibt'"
        )
    radius = int(cfg["data"].get("patch_radius", 5))
    max_steps = int(decoder_cfg.get("rollout_steps", cfg["evaluation"]["steps"]))

    experiment, maps, scenario_index, scenario, num_agents = payload["job"]
    benchmark_root = Path(cfg["pogema"]["benchmark_root"])
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    _register_maps_once(registry, maps)
    starts = scenario["agents_xy"][:num_agents]
    scenario_streams = scenario["targets_xy"][:num_agents]
    targets = [stream[0] for stream in scenario_streams]
    env = wrap_global_guidance(create_env_base(Environment(
        name="Environment", size=_map_size(maps[scenario["map_name"]]),
        map_name=scenario["map_name"], agents_xy=starts, targets_xy=targets,
        possible_targets_xy=sorted({tuple(p) for stream in scenario_streams for p in stream}),
        num_agents=num_agents, max_episode_steps=max_steps, obs_radius=radius,
        observation_type="POMAPF", collision_system="soft", on_target="restart",
        seed=int(scenario.get("seed", cfg["seed"])) + seed,
        with_animation=False,
    )))
    observations, _ = env.reset()
    # Global obstacles are static for the whole job. The reset observation is
    # also the only frame guaranteed to expose every lifelong target, so build
    # the expensive full-map distance fields before online sampling begins.
    grid = np.asarray(observations[0]["global_obstacles"], dtype=np.uint8)
    observation_streams = [
        obs.get("global_lifelong_targets_xy", [obs["global_target_xy"]])
        for obs in observations
    ]
    distance_fields = _precompute_distance_fields(
        grid, [*scenario_streams, *observation_streams],
    )
    h = l = twin_hidden = None
    active_latents = torch.zeros(
        num_agents, system.tokenizer_config.cvae_latent_dim, device=device,
    )
    active_policy_means = torch.zeros_like(active_latents)
    active_policy_logstds = torch.zeros_like(active_latents)
    initialized = torch.zeros(num_agents, device=device, dtype=torch.bool)
    active_ages = torch.zeros(num_agents, device=device, dtype=torch.long)
    safety_reissue = torch.zeros(num_agents, device=device, dtype=torch.bool)
    policy_tokens = 0
    duration_sum = 0.0
    duration_count = 0
    segment_count = 0
    segment_reward_total = 0.0
    latent_kl_total = 0.0
    segment_contexts = torch.zeros(
        num_agents, system.tokenizer_config.hidden_dim, device=device,
    )
    segment_actions: list[list[int]] = [[] for _ in range(num_agents)]
    segment_goals: list[tuple[int, int] | None] = [None] * num_agents
    segment_entry_distances: list[float | None] = [None] * num_agents
    segment_progress = [0.0] * num_agents
    segment_goal_completions = [0.0] * num_agents
    segment_invalid = [0.0] * num_agents
    segment_blocked = [0.0] * num_agents
    task_start_ticks = [0] * num_agents
    trajectory = {
        "frames": [], "latents": [], "policy_means": [], "policy_logstds": [],
        "actions": [], "rewards": [], "dones": [],
        "old_log_probs": [], "old_values": [], "low_inputs": [],
        "centralized_contexts": [],
    }
    reward_total = tick_progress_total = 0.0
    progress_total = invalid_total = blocked_total = goals_total = 0.0
    distance_limit = int(np.iinfo(np.int32).max)

    def distance_at(position: tuple[int, int], goal: tuple[int, int]) -> float | None:
        value = int(_cached_distance_field(distance_fields, grid, goal)[position])
        return None if value >= distance_limit else float(value)

    def close_segments(rows: list[int], end_positions: list[tuple[int, int]]) -> None:
        nonlocal duration_sum, duration_count, segment_count
        nonlocal segment_reward_total, latent_kl_total, reward_total
        nonlocal progress_total, invalid_total, blocked_total, goals_total
        if not rows:
            return
        if not trajectory["rewards"]:
            raise RuntimeError("cannot close a decoder token before its first action")
        chunks = [segment_actions[agent] for agent in rows]
        latent_kl = _decoder_rl_latent_reencoding_kl(
            twin,
            segment_contexts.index_select(0, torch.tensor(rows, device=device)),
            chunks,
            active_policy_means.index_select(0, torch.tensor(rows, device=device)),
            active_policy_logstds.index_select(0, torch.tensor(rows, device=device)),
        )
        completed_progress = []
        for agent in rows:
            delta = float(segment_progress[agent])
            goal = segment_goals[agent]
            end_distance = distance_at(end_positions[agent], goal) if goal is not None else None
            entry_distance = segment_entry_distances[agent]
            delta = _decoder_rl_finish_progress_interval(
                delta, entry_distance, end_distance,
            )
            completed_progress.append(delta)
        progress_t = torch.tensor(completed_progress, device=device)
        goals_t = torch.tensor([segment_goal_completions[a] for a in rows], device=device)
        invalid_t = torch.tensor([segment_invalid[a] for a in rows], device=device)
        blocked_t = torch.tensor([segment_blocked[a] for a in rows], device=device)
        terminal_reward = _decoder_rl_segment_reward(
            goals_t, progress_t, invalid_t, blocked_t, latent_kl,
            goal_weight=goal_weight, progress_weight=progress_weight,
            invalid_penalty=invalid_penalty,
            dynamic_block_penalty=dynamic_block_penalty,
            latent_consistency_weight=latent_consistency_weight,
        )
        reward_tick = trajectory["rewards"][-1]
        for local_row, agent in enumerate(rows):
            reward_tick[agent] += terminal_reward[local_row].cpu()
            duration_sum += float(len(segment_actions[agent]))
            duration_count += 1
            segment_actions[agent] = []
            segment_goals[agent] = None
            segment_entry_distances[agent] = None
            segment_progress[agent] = 0.0
            segment_goal_completions[agent] = 0.0
            segment_invalid[agent] = 0.0
            segment_blocked[agent] = 0.0
        count = len(rows)
        segment_count += count
        segment_reward_total += float(terminal_reward.sum())
        latent_kl_total += float(latent_kl.sum())
        reward_total += float(terminal_reward.sum())
        progress_total += float(progress_t.sum())
        invalid_total += float(invalid_t.sum())
        blocked_total += float(blocked_t.sum())
        goals_total += float(goals_t.sum())

    for tick in range(max_steps):
        positions = [tuple(int(v) for v in obs["global_xy"]) for obs in observations]
        goals = [tuple(int(v) for v in obs["global_target_xy"]) for obs in observations]
        frames_np = _decoder_rl_agent_frames_vectorized(
            grid, positions, goals, radius, distance_fields,
        )
        frames = torch.from_numpy(frames_np).to(device)
        with torch.no_grad():
            twin_hidden, _ = twin.shared_context(
                frames[:, :1], frames[:, 1:2], frames[:, 2:3], twin_hidden,
            )
            policy_spatial = system.policy_backbone(frames)
            decoder_spatial = system.decoder_backbone(frames)
            policy_pooled = policy_spatial.mean(dim=(2, 3))
            decoder_pooled = decoder_spatial.mean(dim=(2, 3))
            h = system.gru_h(
                policy_pooled, torch.zeros_like(policy_pooled) if h is None else h,
            )
            policy_means = system.latent_mean_head(h)
            policy_logstds = system.latent_logstd_head(h).clamp(-4.0, 2.0)
            termination = system.policy_termination_head(h).squeeze(-1)
            low_input = torch.zeros_like(decoder_pooled) if l is None else l
            l = system.gru_l(decoder_pooled, low_input)

            new_token = _decoder_rl_new_token_mask(
                initialized, active_ages, termination, stop_threshold, max_token_len,
            ) | safety_reissue
            new_rows = torch.nonzero(new_token).squeeze(-1)
            if int(new_rows.numel()) > 0:
                row_list = new_rows.tolist()
                close_segments(
                    [agent for agent in row_list if bool(initialized[agent])], positions,
                )
                issued_means = policy_means.index_select(0, new_rows).detach()
                issued_logstds = policy_logstds.index_select(0, new_rows).detach()
                epsilon = torch.randn(
                    issued_means.shape, device=device, dtype=issued_means.dtype,
                    generator=latent_generator,
                )
                issued_latents = issued_means + issued_logstds.exp() * epsilon
                active_latents.index_copy_(
                    0, new_rows, issued_latents,
                )
                active_policy_means.index_copy_(0, new_rows, issued_means)
                active_policy_logstds.index_copy_(0, new_rows, issued_logstds)
                segment_contexts.index_copy_(
                    0, new_rows, twin_hidden.index_select(0, new_rows).detach(),
                )
                initialized.index_fill_(0, new_rows, True)
                active_ages.index_fill_(0, new_rows, 0)
                safety_reissue.index_fill_(0, new_rows, False)
                for agent in row_list:
                    segment_goals[agent] = goals[agent]
                    segment_entry_distances[agent] = distance_at(positions[agent], goals[agent])
                policy_tokens += int(new_rows.numel())

            logits = system.decode(decoder_spatial, active_latents, l)
            distribution = torch.distributions.Categorical(logits=logits)
            actions_t = distribution.sample()
            old_log_probs = distribution.log_prob(actions_t)
            centralized_context = system.centralized_decoder_context(active_latents, l)
            old_values = system.centralized_decoder_value(
                active_latents, l, centralized_context,
            )

        proposed_actions = [int(action) for action in actions_t.tolist()]
        if collision_handling == "reservation_pibt":
            environment_actions, safety_interventions = _decoder_rl_reservation_pibt_actions(
                grid, distance_fields, positions, goals, proposed_actions,
                task_start_ticks, tick,
            )
        else:
            environment_actions = proposed_actions
            safety_interventions = set()
        # PPO stores the sampled proposal and its log-probability. The safety
        # executor only changes the environment transition; segment
        # re-encoding below still uses the realized position delta.
        next_observations, env_rewards, terminated, truncated, _ = env.step(environment_actions)
        if safety_interventions:
            safety_reissue.index_fill_(
                0,
                torch.tensor(sorted(safety_interventions), device=device, dtype=torch.long),
                True,
            )
        next_positions = [
            tuple(int(v) for v in obs["global_xy"]) for obs in next_observations
        ]
        progress, invalid, blocked, completed = _decoder_rl_execution_reward_terms(
            grid, distance_fields, positions, goals, actions_t, next_positions, env_rewards,
        )
        reward = _decoder_rl_tick_progress_reward(progress, tick_progress_weight)
        next_goals = [
            tuple(int(v) for v in obs["global_target_xy"]) for obs in next_observations
        ]
        for agent in range(num_agents):
            segment_actions[agent].append(
                action_from_positions(positions[agent], next_positions[agent])
            )
            segment_invalid[agent] += float(invalid[agent])
            segment_blocked[agent] += float(blocked[agent])
            if bool(completed[agent]):
                task_start_ticks[agent] = tick + 1
                old_end_distance = distance_at(next_positions[agent], goals[agent])
                entry_distance = segment_entry_distances[agent]
                segment_progress[agent] = _decoder_rl_finish_progress_interval(
                    segment_progress[agent], entry_distance, old_end_distance,
                )
                segment_goal_completions[agent] += 1.0
                segment_goals[agent] = next_goals[agent]
                segment_entry_distances[agent] = distance_at(
                    next_positions[agent], next_goals[agent],
                )

        trajectory["frames"].append(frames.cpu().to(torch.float16))
        trajectory["latents"].append(active_latents.cpu())
        trajectory["policy_means"].append(active_policy_means.cpu())
        trajectory["policy_logstds"].append(active_policy_logstds.cpu())
        trajectory["actions"].append(actions_t.cpu())
        trajectory["rewards"].append(reward.cpu())
        trajectory["old_log_probs"].append(old_log_probs.cpu())
        trajectory["old_values"].append(old_values.cpu())
        trajectory["low_inputs"].append(low_input.cpu())
        trajectory["centralized_contexts"].append(centralized_context.cpu())
        tick_reward_sum = float(reward.sum())
        reward_total += tick_reward_sum
        tick_progress_total += tick_reward_sum
        observations = next_observations
        dones = torch.tensor([bool(a or b) for a, b in zip(terminated, truncated)], dtype=torch.bool)
        trajectory["dones"].append(dones)
        active_ages += 1
        h = h.detach(); l = l.detach(); twin_hidden = twin_hidden.detach()
        if bool(dones.all()):
            break

    final_positions = [tuple(int(v) for v in obs["global_xy"]) for obs in observations]
    close_segments(torch.nonzero(initialized).squeeze(-1).tolist(), final_positions)
    return {
        **{name: torch.stack(values, 0) for name, values in trajectory.items()},
        "policy_tokens": policy_tokens,
        "policy_duration_sum": duration_sum,
        "policy_duration_count": duration_count,
        "reward": reward_total,
        "segment_reward": segment_reward_total,
        "tick_progress_reward": tick_progress_total,
        "progress": progress_total,
        "invalid": invalid_total,
        "blocked": blocked_total,
        "goals": goals_total,
        "segments": segment_count,
        "latent_kl_sum": latent_kl_total,
        "steps": len(trajectory["actions"]),
    }


def _environment_decoder_rl_update(
    system,
    twin,
    cfg: dict,
    device: torch.device,
    seed_offset: int,
) -> dict[str, float]:
    decoder_cfg = cfg.get("decoder_rl", {}) or {}
    if not bool(decoder_cfg.get("enabled", False)):
        return {
            "decoder_loss": 0.0, "decoder_progress_reward": 0.0,
            "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0,
            "decoder_reward_score": 0.0, "decoder_goal_completion_rate": 0.0,
            "decoder_dynamic_block_rate": 0.0,
            "decoder_tick_progress_reward": 0.0,
            "decoder_latent_consistency_kl": 0.0, "decoder_segments": 0,
        }
    actor_parameters, critic_parameters = _decoder_rl_parameter_groups(
        system, str(decoder_cfg.get("trainable", "actor_critic")),
    )
    trainable = [*actor_parameters, *critic_parameters]
    if not trainable:
        return {
            "decoder_loss": 0.0, "decoder_progress_reward": 0.0,
            "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0,
            "decoder_reward_score": 0.0, "decoder_goal_completion_rate": 0.0,
            "decoder_dynamic_block_rate": 0.0,
            "decoder_tick_progress_reward": 0.0,
            "decoder_latent_consistency_kl": 0.0, "decoder_segments": 0,
        }

    from .evaluation import _native_jobs

    rollout_workers = max(1, int(decoder_cfg.get("rollout_workers", 4)))
    jobs_per_epoch = int(decoder_cfg.get("rollout_jobs_per_epoch", rollout_workers))
    agent_counts = decoder_cfg.get("rollout_agent_counts")
    train_scenarios = int(decoder_cfg.get(
        "scenario_pool", cfg["data"].get("train_episodes", jobs_per_epoch),
    ))
    candidate_jobs = list(_native_jobs(
        cfg, start_offset=0, count=train_scenarios, agent_counts=agent_counts,
    ))
    if not candidate_jobs:
        return {
            "decoder_loss": 0.0, "decoder_progress_reward": 0.0,
            "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0,
            "decoder_reward_score": 0.0, "decoder_goal_completion_rate": 0.0,
            "decoder_dynamic_block_rate": 0.0,
            "decoder_tick_progress_reward": 0.0,
            "decoder_latent_consistency_kl": 0.0, "decoder_segments": 0,
        }

    actor_learning_rate = float(decoder_cfg.get("learning_rate", 1e-5))
    critic_learning_rate = float(decoder_cfg.get(
        "critic_learning_rate", actor_learning_rate,
    ))
    actor_optimizer = (
        torch.optim.AdamW(actor_parameters, lr=actor_learning_rate)
        if actor_parameters else None
    )
    critic_optimizer = (
        torch.optim.AdamW(critic_parameters, lr=critic_learning_rate)
        if critic_parameters else None
    )
    for key in (
        "goal_completion_weight", "progress_weight", "tick_progress_weight",
        "invalid_static_penalty", "dynamic_block_penalty",
        "latent_consistency_weight",
    ):
        if float(decoder_cfg.get(key, 0.0)) < 0:
            raise ValueError(f"decoder_rl.{key} must be non-negative")
    collision_handling = str(decoder_cfg.get("collision_handling", "soft_collision"))
    if collision_handling not in {"soft_collision", "reservation_pibt"}:
        raise ValueError(
            "decoder_rl.collision_handling must be 'soft_collision' or 'reservation_pibt'"
        )
    entropy_weight = float(decoder_cfg.get("entropy_weight", 0.0))
    twin.to(device).eval()
    for parameter in twin.parameters():
        parameter.requires_grad_(False)
    max_epochs = int(decoder_cfg.get("max_epochs", decoder_cfg.get("epochs", 8)))
    min_epochs = int(decoder_cfg.get("min_epochs", 1))
    patience = int(decoder_cfg.get("patience", 2))
    min_delta = float(decoder_cfg.get("min_delta", 1e-4))
    gamma = float(decoder_cfg.get("gamma", 0.97))
    gae_lambda = float(decoder_cfg.get("gae_lambda", 0.95))
    ppo_epochs = int(decoder_cfg.get("ppo_epochs", 4))
    ppo_minibatch_size = int(decoder_cfg.get("ppo_minibatch_size", 4096))
    ppo_clip_ratio = float(decoder_cfg.get("ppo_clip_ratio", 0.2))
    if ppo_epochs <= 0:
        raise ValueError("decoder_rl.ppo_epochs must be positive")
    if ppo_minibatch_size <= 0:
        raise ValueError("decoder_rl.ppo_minibatch_size must be positive")
    if not 0.0 < ppo_clip_ratio < 1.0:
        raise ValueError("decoder_rl.ppo_clip_ratio must be between 0 and 1")
    value_weight = float(decoder_cfg.get("value_weight", 0.5))
    max_grad_norm = float(decoder_cfg.get("max_grad_norm", 1.0))
    actor_max_grad_norm = float(decoder_cfg.get("actor_max_grad_norm", max_grad_norm))
    critic_max_grad_norm = float(decoder_cfg.get("critic_max_grad_norm", max_grad_norm))
    rollout_device = str(decoder_cfg.get("rollout_device", "cpu"))
    # if torch.device(rollout_device).type != "cpu":
    #     raise ValueError("decoder_rl.rollout_device currently supports only 'cpu'")
    validation_jobs_count = int(decoder_cfg.get(
        "validation_jobs", min(jobs_per_epoch, 8),
    ))
    validation_scenarios = int(decoder_cfg.get(
        "validation_scenario_pool", cfg["data"].get("val_episodes", validation_jobs_count),
    ))
    validation_agent_counts = decoder_cfg.get("validation_agent_counts", agent_counts)
    validation_seed = int(seed_offset) + 80_000_000
    validation_candidate_jobs = list(_native_jobs(
        cfg,
        tail=validation_scenarios,
        agent_counts=validation_agent_counts,
    ))
    if not validation_candidate_jobs:
        raise ValueError(
            "decoder_rl fixed validation has no scenarios; check "
            "validation_start_offset / validation_scenario_pool against the "
            "scenario pool"
        )
    validation_jobs_fixed = _sample_distinct_scenario_jobs(
        validation_candidate_jobs,
        validation_jobs_count,
        validation_seed,
    )
    best_reward, stale = -math.inf, 0
    best_trainable_state = None
    best_metrics = None
    last = {
        "loss": 0.0, "reward": 0.0, "segment_reward": 0.0,
        "tick_progress_reward": 0.0, "progress": 0.0, "invalid": 0.0,
        "blocked": 0.0, "goals": 0.0, "steps": 0.0,
        "segments": 0, "latent_kl_sum": 0.0,
        "approx_kl": 0.0, "clip_fraction": 0.0, "ppo_updates": 0,
        "actor_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
        "policy_tokens": 0, "policy_duration_sum": 0.0, "policy_duration_count": 0,
    }
    with tempfile.TemporaryDirectory(prefix="token_lmapf_decoder_rl_") as temp_dir:
        snapshot_path = Path(temp_dir) / "sampling.pt"
        for epoch in range(1, max_epochs + 1):
            epoch_seed = int(seed_offset) + epoch * 100_000
            jobs = _sample_distinct_scenario_jobs(candidate_jobs, jobs_per_epoch, epoch_seed)
            system.to(device).eval()
            _save_system(system, twin, snapshot_path)
            payloads = [
                {
                    "cfg": cfg, "checkpoint": str(snapshot_path), "job": job,
                    "epoch": epoch, "job_index": job_index,
                    "seed": epoch_seed + job_index,
                    "device": rollout_device,
                }
                for job_index, job in enumerate(jobs)
            ]
            worker_count = min(rollout_workers, len(payloads))
            if worker_count <= 1:
                results = [_decoder_rl_rollout_job(payload) for payload in payloads]
            else:
                with ProcessPoolExecutor(max_workers=worker_count) as pool:
                    result_iter = pool.map(_decoder_rl_rollout_job, payloads)
                    if bool(decoder_cfg.get("progress", True)):
                        result_iter = tqdm(
                            result_iter, total=len(payloads),
                            desc=f"decoder env rl {epoch} x{worker_count}", leave=False,
                        )
                    results = list(result_iter)

            # Freeze GAE from the sampling snapshot, then reuse this same
            # rollout batch for K PPO epochs.
            system.eval()
            totals = {
                "loss": 0.0, "reward": 0.0, "segment_reward": 0.0,
                "tick_progress_reward": 0.0, "progress": 0.0, "invalid": 0.0,
                "blocked": 0.0, "goals": 0.0, "steps": 0.0,
                "segments": 0, "latent_kl_sum": 0.0,
                "approx_kl": 0.0, "clip_fraction": 0.0, "ppo_updates": 0,
                "actor_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                "policy_tokens": 0, "policy_duration_sum": 0.0, "policy_duration_count": 0,
            }
            nonempty = [result for result in results if int(result["steps"]) > 0]
            for result in nonempty:
                rewards = result["rewards"].float()
                dones = result["dones"].bool()
                old_values = result["old_values"].float()
                advantages, returns = _ppo_gae(
                    rewards, dones, old_values, gamma, gae_lambda,
                )
                result["advantages"] = advantages
                result["returns"] = returns

                totals["reward"] += float(result["reward"])
                totals["segment_reward"] += float(result["segment_reward"])
                totals["tick_progress_reward"] += float(result["tick_progress_reward"])
                totals["progress"] += float(result["progress"])
                totals["invalid"] += float(result["invalid"])
                totals["blocked"] += float(result["blocked"])
                totals["goals"] += float(result["goals"])
                totals["steps"] += float(result["steps"])
                totals["segments"] += int(result["segments"])
                totals["latent_kl_sum"] += float(result["latent_kl_sum"])
                totals["policy_tokens"] += int(result["policy_tokens"])
                totals["policy_duration_sum"] += float(result["policy_duration_sum"])
                totals["policy_duration_count"] += int(result["policy_duration_count"])

            if nonempty:
                flat = {
                    "frames": torch.cat([
                        result["frames"].reshape(-1, *result["frames"].shape[2:])
                        for result in nonempty
                    ]),
                    "latents": torch.cat([
                        result["latents"].reshape(-1, result["latents"].shape[-1])
                        for result in nonempty
                    ]),
                    "actions": torch.cat([result["actions"].reshape(-1) for result in nonempty]),
                    "old_log_probs": torch.cat([
                        result["old_log_probs"].reshape(-1) for result in nonempty
                    ]),
                    "old_values": torch.cat([
                        result["old_values"].reshape(-1) for result in nonempty
                    ]),
                    "low_inputs": torch.cat([
                        result["low_inputs"].reshape(-1, result["low_inputs"].shape[-1])
                        for result in nonempty
                    ]),
                    "centralized_contexts": torch.cat([
                        result["centralized_contexts"].reshape(
                            -1, result["centralized_contexts"].shape[-1]
                        )
                        for result in nonempty
                    ]),
                    "advantages": torch.cat([
                        result["advantages"].reshape(-1) for result in nonempty
                    ]),
                    "returns": torch.cat([result["returns"].reshape(-1) for result in nonempty]),
                }
                if int(flat["advantages"].numel()) > 1:
                    flat["advantages"] = (
                        flat["advantages"] - flat["advantages"].mean()
                    ) / (flat["advantages"].std(unbiased=False) + 1e-6)
                sample_count = int(flat["actions"].numel())
                # Keep the complete sampled PPO batch resident on the learner
                # device. Reusing it for K PPO epochs avoids CPU gathers and a
                # PCIe transfer for every minibatch.
                flat_gpu = {
                    "frames": flat["frames"].to(
                        device=device, dtype=torch.float32, non_blocking=True,
                    ),
                    "latents": flat["latents"].to(
                        device=device, dtype=torch.float32, non_blocking=True,
                    ),
                    "actions": flat["actions"].to(device=device, non_blocking=True),
                    "old_log_probs": flat["old_log_probs"].to(
                        device=device, non_blocking=True,
                    ),
                    "low_inputs": flat["low_inputs"].to(
                        device=device, dtype=torch.float32, non_blocking=True,
                    ),
                    "centralized_contexts": flat["centralized_contexts"].to(
                        device=device, dtype=torch.float32, non_blocking=True,
                    ),
                    "advantages": flat["advantages"].to(device=device, non_blocking=True),
                    "returns": flat["returns"].to(device=device, non_blocking=True),
                }
                generator = torch.Generator(device=device).manual_seed(epoch_seed + 17)
                for _ in range(ppo_epochs):
                    permutation = torch.randperm(
                        sample_count, generator=generator, device=device,
                    )
                    for lo in range(0, sample_count, ppo_minibatch_size):
                        indices = permutation[lo : lo + ppo_minibatch_size]
                        frames_mb = flat_gpu["frames"].index_select(0, indices)
                        latents_mb = flat_gpu["latents"].index_select(0, indices)
                        low_inputs_mb = flat_gpu["low_inputs"].index_select(0, indices)
                        with torch.no_grad():
                            decoder_spatial_mb = system.decoder_backbone(frames_mb)
                            decoder_pooled_mb = decoder_spatial_mb.mean(dim=(2, 3))
                        low_state_mb = system.gru_l(
                            decoder_pooled_mb.detach(), low_inputs_mb.detach(),
                        )
                        logits_mb = system.decode(
                            decoder_spatial_mb, latents_mb, low_state_mb,
                        )
                        distribution = torch.distributions.Categorical(logits=logits_mb)
                        actions_mb = flat_gpu["actions"].index_select(0, indices)
                        new_log_probs = distribution.log_prob(actions_mb)
                        old_log_probs = flat_gpu["old_log_probs"].index_select(0, indices)
                        advantages_mb = flat_gpu["advantages"].index_select(0, indices)
                        actor_loss, approx_kl, clip_fraction = _ppo_clipped_policy_loss(
                            new_log_probs, old_log_probs, advantages_mb, ppo_clip_ratio,
                        )
                        centralized_context_mb = flat_gpu["centralized_contexts"].index_select(
                            0, indices,
                        )
                        # The centralized critic consumes the sampled joint
                        # context as state, but its value gradient must not
                        # update the actor's recurrent representation.
                        values_mb = system.centralized_decoder_value(
                            latents_mb.detach(), low_state_mb.detach(),
                            centralized_context_mb.detach(),
                        )
                        returns_mb = flat_gpu["returns"].index_select(0, indices)
                        value_loss = torch.nn.functional.mse_loss(values_mb, returns_mb)
                        entropy = distribution.entropy().mean()
                        actor_objective = actor_loss - entropy_weight * entropy
                        critic_objective = value_weight * value_loss
                        if actor_optimizer is not None:
                            actor_optimizer.zero_grad(set_to_none=True)
                            actor_objective.backward()
                            torch.nn.utils.clip_grad_norm_(
                                actor_parameters, actor_max_grad_norm,
                            )
                            actor_optimizer.step()
                        if critic_optimizer is not None:
                            critic_optimizer.zero_grad(set_to_none=True)
                            critic_objective.backward()
                            torch.nn.utils.clip_grad_norm_(
                                critic_parameters, critic_max_grad_norm,
                            )
                            critic_optimizer.step()
                        loss = actor_objective.detach() + critic_objective.detach()
                        totals["loss"] += float(loss.detach())
                        totals["approx_kl"] += float(approx_kl.detach())
                        totals["clip_fraction"] += float(clip_fraction.detach())
                        totals["actor_loss"] += float(actor_loss.detach())
                        totals["value_loss"] += float(value_loss.detach())
                        totals["entropy"] += float(entropy.detach())
                        totals["ppo_updates"] += 1
                update_count = max(int(totals["ppo_updates"]), 1)
                totals["loss"] /= update_count
                totals["approx_kl"] /= update_count
                totals["clip_fraction"] /= update_count
                totals["actor_loss"] /= update_count
                totals["value_loss"] /= update_count
                totals["entropy"] /= update_count
            last = totals
            segment_denominator = max(totals["segments"], 1)
            reward_monitor = totals["reward"] / segment_denominator
            # Fixed validation rollout: evaluate the post-update system on
            # the same held-out jobs every epoch. Only this reward selects
            # the best checkpoint and drives early stopping.
            validation_snapshot_path = Path(temp_dir) / "validation.pt"
            _save_system(system, twin, validation_snapshot_path)
            validation_payloads = [
                {
                    "cfg": cfg, "checkpoint": str(validation_snapshot_path), "job": job,
                    "epoch": epoch, "job_index": job_index,
                    "seed": validation_seed + job_index,
                    "device": rollout_device,
                }
                for job_index, job in enumerate(validation_jobs_fixed)
            ]
            validation_worker_count = min(rollout_workers, len(validation_payloads))
            if validation_worker_count <= 1:
                validation_results = [
                    _decoder_rl_rollout_job(payload) for payload in validation_payloads
                ]
            else:
                with ProcessPoolExecutor(max_workers=validation_worker_count) as pool:
                    result_iter = pool.map(_decoder_rl_rollout_job, validation_payloads)
                    if bool(decoder_cfg.get("progress", True)):
                        result_iter = tqdm(
                            result_iter, total=len(validation_payloads),
                            desc=f"decoder val {epoch} x{validation_worker_count}",
                            leave=False,
                        )
                    validation_results = list(result_iter)
            validation_segments = max(
                sum(int(result["segments"]) for result in validation_results), 1,
            )
            validation_reward_monitor = (
                sum(float(result["reward"]) for result in validation_results)
                / validation_segments
            )
            validation_metrics = {
                "validation_reward_score": validation_reward_monitor,
                "validation_goal_completion": (
                    sum(float(result["goals"]) for result in validation_results)
                    / validation_segments
                ),
                "validation_dynamic_blocked": (
                    sum(float(result["blocked"]) for result in validation_results)
                    / validation_segments
                ),
                "validation_invalid_static": (
                    sum(float(result["invalid"]) for result in validation_results)
                    / validation_segments
                ),
                "validation_segments": int(sum(
                    int(result["segments"]) for result in validation_results
                )),
            }
            print(json.dumps({
                "stage": "decoder_rl", "epoch": epoch,
                "loss": totals["loss"],
                "ppo_approx_kl": totals["approx_kl"],
                "ppo_clip_fraction": totals["clip_fraction"],
                "ppo_updates": totals["ppo_updates"],
                "mappo_actor_loss": totals["actor_loss"],
                "mappo_central_value_loss": totals["value_loss"],
                "mappo_entropy": totals["entropy"],
                "reward_score": reward_monitor,
                "validation_reward_score": validation_reward_monitor,
                "segment_reward": totals["segment_reward"] / segment_denominator,
                "tick_progress_reward": totals["tick_progress_reward"] / segment_denominator,
                "latent_consistency_kl": totals["latent_kl_sum"] / segment_denominator,
                "goal_completion": totals["goals"] / segment_denominator,
                "progress": totals["progress"] / segment_denominator,
                "invalid_static": totals["invalid"] / segment_denominator,
                "dynamic_blocked": totals["blocked"] / segment_denominator,
                "segments": totals["segments"],
                "policy_tokens": totals["policy_tokens"],
            }))
            if validation_reward_monitor > best_reward + min_delta:
                best_reward, stale = validation_reward_monitor, 0
                # Save the post-update state (not the pre-rollout snapshot).
                best_trainable_state = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in system.named_parameters()
                    if parameter.requires_grad
                }
                best_metrics = dict(totals)
                best_metrics.update(validation_metrics)
            else:
                stale += 1
            if epoch >= min_epochs and patience > 0 and stale >= patience:
                break
    if best_trainable_state is not None:
        with torch.no_grad():
            for name, parameter in system.named_parameters():
                if name in best_trainable_state:
                    parameter.copy_(best_trainable_state[name].to(parameter.device))
        last = best_metrics
    result = {
        "decoder_loss": last["loss"],
        "decoder_reward_score": last["reward"] / max(last["segments"], 1),
        "decoder_goal_completion_rate": last["goals"] / max(last["segments"], 1),
        "decoder_progress_reward": last["progress"] / max(last["segments"], 1),
        "decoder_tick_progress_reward": (
            last["tick_progress_reward"] / max(last["segments"], 1)
        ),
        "decoder_invalid_static_rate": last["invalid"] / max(last["segments"], 1),
        "decoder_dynamic_block_rate": last["blocked"] / max(last["segments"], 1),
        "decoder_latent_consistency_kl": (
            last["latent_kl_sum"] / max(last["segments"], 1)
        ),
        "decoder_segments": int(last["segments"]),
        "decoder_epochs": float(epoch),
        "decoder_ppo_approx_kl": last["approx_kl"],
        "decoder_ppo_clip_fraction": last["clip_fraction"],
        "decoder_ppo_updates": int(last["ppo_updates"]),
        "decoder_mappo_actor_loss": last["actor_loss"],
        "decoder_mappo_central_value_loss": last["value_loss"],
        "decoder_mappo_entropy": last["entropy"],
        "policy_tokens": int(last["policy_tokens"]),
        "policy_mean_duration": (
            last["policy_duration_sum"] / max(last["policy_duration_count"], 1)
        ),
        "decoder_validation_reward_score": last.get(
            "validation_reward_score", best_reward,
        ),
        "decoder_validation_goal_completion": last.get(
            "validation_goal_completion", 0.0,
        ),
        "decoder_validation_dynamic_blocked": last.get(
            "validation_dynamic_blocked", 0.0,
        ),
        "decoder_validation_invalid_static": last.get(
            "validation_invalid_static", 0.0,
        ),
        "decoder_validation_segments": int(last.get("validation_segments", 0)),
    }
    return result


def _rhcr(observations: list[dict], horizon: int) -> tuple["RHCRInference", list[int]]:
    algorithms = Path("pogema-benchmark") / "algorithms"
    if str(algorithms) not in sys.path:
        sys.path.insert(0, str(algorithms))
    from rhcr_cpp.rhcr import RHCRConfig, RHCRInference

    rhcr = RHCRInference(RHCRConfig(
        # time_limit 10s is enough for the eval; branch replay plans from
        # crowded mid-episode states (up to 96 agents) where PBS can time
        # out, and the LRAStar fallback plans agents independently �?        # colliding paths �?the C++ exits the process. Give the replay
        # solver headroom so PBS finishes and the plan stays valid.
        name="RHCR", simulation_window=5, planning_window=10,
        time_limit=30, low_level_planner="SIPP", solver="PBS",
    ))
    init = [
        {**obs, "after_reset": True, "max_episode_steps": horizon}
        for obs in observations
    ]
    # The after_reset act() initialises the C++ system AND returns the
    # step-0->1 actions (it advances the internal plan clock by one).
    # Return them so the caller can apply the first step �?the SFT
    # collection applies every action including the first (env.step), so
    # the branch replay must too, otherwise Python-side positions drift
    # from the RHCR plan by one step on turns.
    first_actions = [int(a) for a in rhcr.act(init)]
    return rhcr, first_actions


def _branch_observations(positions, targets, grid, streams):
    return [
        {
            "global_xy": position, "global_target_xy": target,
            "global_obstacles": grid, "global_lifelong_targets_xy": stream,
        }
        for position, target, stream in zip(positions, targets, streams)
    ]


def _raw_distance_patch(field: np.ndarray, position: tuple[int, int], radius: int) -> np.ndarray:
    return extract_patch(field, position, radius, pad=np.iinfo(np.int32).max).astype(np.float32)


def _agent_frame(
    grid: np.ndarray,
    positions: list[tuple[int, int]],
    targets: list[tuple[int, int]],
    agent: int,
    radius: int,
    field: np.ndarray | None = None,
) -> np.ndarray:
    side = 2 * radius + 1
    position = positions[agent]
    target = targets[agent]
    patch = mark_target_patch(extract_patch(grid, position, radius), position, target, radius)
    dynamic = np.zeros((side, side), dtype=np.float32)
    for other, other_position in enumerate(positions):
        if other == agent:
            continue
        x = int(other_position[0]) - int(position[0]) + radius
        y = int(other_position[1]) - int(position[1]) + radius
        if 0 <= x < side and 0 <= y < side:
            dynamic[x, y] = 1.0
    guidance = distance_patch_from_field(
        distance_field(grid, target) if field is None else field, position, radius
    )
    return np.stack((patch, dynamic, guidance)).astype(np.float32)


def _rhcr_horizon_segments(
    actions: list[int],
    positions: list[tuple[int, int]],
    targets: list[tuple[int, int]],
    grid: np.ndarray,
    max_len: int,
    event_min_len: int,
) -> list[tuple[int, int]]:
    """Partition a complete RHCR horizon with the offline event rule."""
    if not actions:
        return []
    start = 0
    segments: list[tuple[int, int]] = []
    for tick in range(1, len(actions)):
        if _boundary(
            actions, positions, targets, grid, start, tick,
            int(max_len), int(event_min_len),
        ) is None:
            continue
        segments.append((start, tick - start))
        start = tick
    if start < len(actions):
        segments.append((start, len(actions) - start))
    return segments


def build_expert_branch_replay(
    anchor: dict,
    horizon: int,
    event_min_len: int,
    radius: int,
    max_segment_len: int | None = None,
) -> dict:
    """CPU-side RHCR replay, frame construction, action extraction, and event slicing."""
    positions = [tuple(int(v) for v in p) for p in anchor["positions"]]
    targets = [tuple(int(v) for v in t) for t in anchor["targets"]]
    streams = [list(stream) for stream in anchor["streams"]]
    grid = np.asarray(anchor["grid"], dtype=np.uint8)
    focal = int(anchor["focal"])
    exec_frames = np.asarray(anchor["exec_frames"], dtype=np.float32)
    exec_raw_distances = np.asarray(anchor["exec_raw_distances"], dtype=np.float32)
    history_len = int(exec_frames.shape[0])
    horizon = int(horizon)
    radius = int(radius)
    max_segment_len = horizon if max_segment_len is None else int(max_segment_len)

    pad = horizon + 6
    init_streams = [
        list(stream) + [stream[-1]] * pad if len(stream) else list(stream)
        for stream in streams
    ]
    rhcr, first_actions = _rhcr(_branch_observations(positions, targets, grid, init_streams), horizon)
    trajectories: list[list[tuple[int, int]]] = [list(positions)]
    target_trajectories: list[list[tuple[int, int]]] = [list(targets)]
    all_actions: list[list[int]] = [first_actions]
    positions = [apply_action(p, a) for p, a in zip(positions, first_actions)]
    for i, position in enumerate(positions):
        if position == targets[i] and len(streams[i]) > 1:
            targets[i] = tuple(int(v) for v in streams[i][1])
            streams[i] = streams[i][1:]
    trajectories.append(list(positions))
    target_trajectories.append(list(targets))
    for _ in range(horizon - 1):
        actions = [int(a) for a in rhcr.act(_branch_observations(positions, targets, grid, streams))]
        all_actions.append(actions)
        positions = [apply_action(p, a) for p, a in zip(positions, actions)]
        for i, position in enumerate(positions):
            if position == targets[i] and len(streams[i]) > 1:
                targets[i] = tuple(int(v) for v in streams[i][1])
                streams[i] = streams[i][1:]
        trajectories.append(list(positions))
        target_trajectories.append(list(targets))

    frames = np.zeros((horizon, 3, 2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    raw_distances = np.zeros((horizon, 2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    for tick in range(horizon):
        tick_targets = target_trajectories[tick + 1]
        field = distance_field(grid, tick_targets[focal])
        frames[tick] = _agent_frame(
            grid, trajectories[tick + 1], tick_targets, focal, radius, field,
        )
        raw_distances[tick] = _raw_distance_patch(field, trajectories[tick + 1][focal], radius)

    focal_actions = [tick[focal] for tick in all_actions]
    focal_positions = [trajectory[focal] for trajectory in trajectories[: horizon + 1]]
    focal_targets = [target[focal] for target in target_trajectories[: horizon + 1]]
    segments = _rhcr_horizon_segments(
        focal_actions, focal_positions, focal_targets, grid,
        max_segment_len, int(event_min_len),
    )
    if not segments or segments[0][0] != 0:
        raise RuntimeError("RHCR first-segment replay did not start at tick zero")
    first_length = int(segments[0][1])
    segments = [(0, first_length)]

    return {
        "frames": np.concatenate((exec_frames, frames[:first_length]), axis=0),
        "raw_distances": np.concatenate((exec_raw_distances, raw_distances[:first_length]), axis=0),
        "focal_actions": np.asarray(focal_actions[:first_length], dtype=np.int64),
        "segments": segments,
        "history_len": history_len,
    }


def build_expert_group_replays(
    anchors: list[dict],
    horizon: int,
    event_min_len: int,
    radius: int,
    max_segment_len: int,
) -> list[dict]:
    """Run RHCR once for a joint state and extract multiple focal segments."""
    if not anchors:
        return []
    reference = anchors[0]
    positions = [tuple(int(v) for v in point) for point in reference["positions"]]
    targets = [tuple(int(v) for v in target) for target in reference["targets"]]
    streams = [list(stream) for stream in reference["streams"]]
    grid = np.asarray(reference["grid"], dtype=np.uint8)
    for anchor in anchors[1:]:
        if anchor.get("group_key") != reference.get("group_key"):
            raise ValueError("grouped RHCR anchors must share one job/tick key")
        if anchor["positions"] != reference["positions"] or anchor["targets"] != reference["targets"]:
            raise ValueError("grouped RHCR anchors do not share the same joint state")

    horizon = int(horizon)
    pad = horizon + 6
    init_streams = [
        list(stream) + [stream[-1]] * pad if len(stream) else list(stream)
        for stream in streams
    ]
    rhcr, first_actions = _rhcr(
        _branch_observations(positions, targets, grid, init_streams), horizon,
    )
    trajectories: list[list[tuple[int, int]]] = [list(positions)]
    target_trajectories: list[list[tuple[int, int]]] = [list(targets)]
    all_actions: list[list[int]] = [first_actions]
    positions = [apply_action(position, action) for position, action in zip(positions, first_actions)]
    for agent, position in enumerate(positions):
        if position == targets[agent] and len(streams[agent]) > 1:
            targets[agent] = tuple(int(v) for v in streams[agent][1])
            streams[agent] = streams[agent][1:]
    trajectories.append(list(positions))
    target_trajectories.append(list(targets))
    for _ in range(horizon - 1):
        actions = [
            int(action) for action in rhcr.act(
                _branch_observations(positions, targets, grid, streams)
            )
        ]
        all_actions.append(actions)
        positions = [apply_action(position, action) for position, action in zip(positions, actions)]
        for agent, position in enumerate(positions):
            if position == targets[agent] and len(streams[agent]) > 1:
                targets[agent] = tuple(int(v) for v in streams[agent][1])
                streams[agent] = streams[agent][1:]
        trajectories.append(list(positions))
        target_trajectories.append(list(targets))

    replays: list[dict] = []
    for anchor in anchors:
        focal = int(anchor["focal"])
        focal_actions = [actions[focal] for actions in all_actions]
        focal_positions = [trajectory[focal] for trajectory in trajectories]
        focal_targets = [target[focal] for target in target_trajectories]
        segments = _rhcr_horizon_segments(
            focal_actions, focal_positions, focal_targets, grid,
            int(max_segment_len), int(event_min_len),
        )
        if not segments or int(segments[0][0]) != 0:
            raise RuntimeError("grouped RHCR first segment did not start at zero")
        first_length = int(segments[0][1])
        frames = np.zeros(
            (first_length, 3, 2 * int(radius) + 1, 2 * int(radius) + 1), dtype=np.float32,
        )
        raw_distances = np.zeros(
            (first_length, 2 * int(radius) + 1, 2 * int(radius) + 1), dtype=np.float32,
        )
        for tick in range(first_length):
            tick_targets = target_trajectories[tick + 1]
            field = distance_field(grid, tick_targets[focal])
            frames[tick] = _agent_frame(
                grid, trajectories[tick + 1], tick_targets, focal, int(radius), field,
            )
            raw_distances[tick] = _raw_distance_patch(
                field, trajectories[tick + 1][focal], int(radius),
            )
        exec_frames = np.asarray(anchor["exec_frames"], dtype=np.float32)
        exec_raw_distances = np.asarray(anchor["exec_raw_distances"], dtype=np.float32)
        replays.append({
            "frames": np.concatenate((exec_frames, frames), axis=0),
            "raw_distances": np.concatenate(
                (exec_raw_distances, raw_distances), axis=0,
            ),
            "focal_actions": np.asarray(focal_actions[:first_length], dtype=np.int64),
            "segments": [(0, first_length)],
            "history_len": int(exec_frames.shape[0]),
        })
    return replays


def prepare_expert_branch(replay: dict, device: torch.device) -> dict:
    """Convert one first-segment RHCR replay into aligned IL tensors."""
    frames_np = np.asarray(replay["frames"], dtype=np.float32)
    raw_distances_np = np.asarray(replay["raw_distances"], dtype=np.float32)
    focal_actions = np.asarray(replay["focal_actions"], dtype=np.int64)
    segments = [(int(start), int(length)) for start, length in replay["segments"]]
    history_len = int(replay["history_len"])
    frames_t = torch.from_numpy(frames_np).to(device)
    total_ticks = int(frames_t.shape[0])
    actions = torch.zeros(total_ticks, dtype=torch.long)
    termination = torch.zeros(total_ticks)
    covered = torch.zeros(total_ticks, dtype=torch.bool)
    starts = torch.zeros(total_ticks, dtype=torch.bool)
    segment_lengths = torch.zeros(total_ticks, dtype=torch.long)
    if len(segments) != 1 or int(segments[0][0]) != 0:
        raise ValueError("policy IL requires exactly the first RHCR segment")
    length = int(segments[0][1])
    tick = history_len - 1
    if length <= 0 or tick + length > total_ticks:
        raise ValueError("invalid first RHCR segment alignment")
    segment_lengths[tick] = length
    actions[tick : tick + length] = torch.tensor(
        focal_actions[:length], dtype=torch.long,
    )
    # Termination is a pre-action renewal label. The first segment begins at
    # ``tick`` without a prior token; its positive boundary is the frame just
    # after all ``length`` expert actions have executed.
    termination[tick + length] = 1.0
    covered[tick : tick + length] = True
    starts[tick] = True

    return {
        "frames": frames_t,
        "raw_distances": torch.from_numpy(raw_distances_np).to(device),
        "actions": actions, "termination": termination,
        "covered": covered, "segment_starts": starts,
        "segment_lengths": segment_lengths,
        "history_len": history_len,
        "n_segments": len(segments),
    }


def build_expert_branches(
    anchors: list[dict], horizon: int, event_min_len: int, radius: int,
    device: torch.device, twin, workers: int = 0, progress: bool = True,
) -> list[dict]:
    """Build first segments, sharing one joint RHCR replay per job/tick."""
    workers = max(int(workers), 0)
    grouped: dict[str, list[dict]] = {}
    for index, anchor in enumerate(anchors):
        grouped.setdefault(str(anchor.get("group_key", f"unique:{index}")), []).append(anchor)
    anchor_groups = list(grouped.values())
    if workers <= 1:
        group_iter = (
            build_expert_group_replays(
                group, horizon, event_min_len, radius, int(twin.config.max_len),
            )
            for group in anchor_groups
        )
        grouped_replays = list(tqdm(
            group_iter, total=len(anchor_groups), desc="joint branch replay", leave=False,
        )) if progress else list(group_iter)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            group_iter = pool.map(
                build_expert_group_replays,
                anchor_groups,
                [horizon] * len(anchor_groups),
                [event_min_len] * len(anchor_groups),
                [radius] * len(anchor_groups),
                [int(twin.config.max_len)] * len(anchor_groups),
            )
            grouped_replays = list(tqdm(
                group_iter, total=len(anchor_groups),
                desc=f"joint branch replay x{workers}", leave=False,
            )) if progress else list(group_iter)
    replays = [replay for group_replays in grouped_replays for replay in group_replays]
    prepare_iter = (prepare_expert_branch(replay, device) for replay in replays)
    return list(tqdm(prepare_iter, total=len(replays), desc="branch prepare", leave=False)) if progress else list(prepare_iter)


def _stack_branches(branches: list[dict], device: torch.device) -> dict:
    """Stack branch samples into one training batch."""
    ticks = [branch["frames"].shape[0] for branch in branches]
    max_ticks = max(ticks)
    frames = torch.zeros(len(branches), max_ticks, *branches[0]["frames"].shape[1:])
    raw_distances = torch.zeros(len(branches), max_ticks, *branches[0]["frames"].shape[2:])
    actions = torch.zeros(len(branches), max_ticks, dtype=torch.long)
    termination = torch.zeros(len(branches), max_ticks)
    covered = torch.zeros(len(branches), max_ticks, dtype=torch.bool)
    starts = torch.zeros(len(branches), max_ticks, dtype=torch.bool)
    segment_lengths = torch.zeros(len(branches), max_ticks, dtype=torch.long)
    for row, branch in enumerate(branches):
        tick_count = branch["frames"].shape[0]
        frames[row, :tick_count] = branch["frames"]
        raw_distances[row, :tick_count] = branch["raw_distances"]
        actions[row, :tick_count] = branch["actions"]
        termination[row, :tick_count] = branch["termination"]
        covered[row, :tick_count] = branch["covered"]
        starts[row, :tick_count] = branch["segment_starts"]
        segment_lengths[row, :tick_count] = branch["segment_lengths"]
    return {
        "frames": frames.to(device),
        "raw_distances": raw_distances.to(device),
        "actions": actions.to(device), "termination": termination.to(device),
        "covered": covered.to(device), "segment_starts": starts.to(device),
        "segment_lengths": segment_lengths.to(device),
    }


@torch.no_grad()
def _evaluate_policy_il_branches(
    system,
    branches: list[dict],
    batch_size: int,
    device: torch.device,
    imitation_kwargs: dict,
    epsilon_seed: int = 0,
) -> dict[str, float]:
    """Evaluate one immutable branch set without changing model state."""
    if not branches:
        raise ValueError("policy IL validation requires at least one branch")
    system.eval()
    names = (
        "loss", "behavior_action_loss", "termination_duration_loss",
        "action_accuracy", "first_action_accuracy", "exact_segment_accuracy",
        "endpoint_accuracy", "predicted_termination_rate", "expert_termination_rate",
        "predicted_mean_duration", "expert_mean_duration",
        "early_termination_rate", "late_termination_rate",
    )
    totals = {name: 0.0 for name in names}
    steps = 0
    generator = torch.Generator(device=device).manual_seed(int(epsilon_seed))
    for lo in range(0, len(branches), int(batch_size)):
        mini = _stack_branches(branches[lo : lo + int(batch_size)], device)
        epsilon = torch.randn(
            (*mini["frames"].shape[:2], system.tokenizer_config.cvae_latent_dim),
            device=device, dtype=mini["frames"].dtype, generator=generator,
        )
        out = system.action_imitation_unroll(
            mini["frames"], mini["actions"],
            mini["termination"], mini["covered"], mini["segment_starts"],
            mini["segment_lengths"], epsilon=epsilon, **imitation_kwargs,
        )
        for name in names:
            totals[name] += float(out[name].detach())
        steps += 1
    return {name: value / max(steps, 1) for name, value in totals.items()}


def _make_controller(
    config: dict,
    system_path: Path,
    device: torch.device,
    inference_device: str | torch.device | None = None,
    inference_threads: int | None = None,
):
    from .pogema_integration import TokenLMAPFConfig, TokenLMAPFInference

    evaluation = config.get("evaluation", {}) or {}
    return TokenLMAPFInference(TokenLMAPFConfig(
        name="TokenLMAPF",
        tokenizer_path="",
        policy_path="",
        system_path=str(system_path),
        patch_radius=int(config["data"]["patch_radius"]),
        inference_threads=int(
            evaluation.get("inference_threads", 1)
            if inference_threads is None else inference_threads
        ),
        device=str(
            evaluation.get("inference_device", device)
            if inference_device is None else inference_device
        ),
        fill_congestion_weight=float(evaluation.get("fill_congestion_weight", 0.5)),
        reset_recurrent_on_task=bool(evaluation.get("reset_recurrent_on_task", False)),
        random_latent_seed=int(evaluation.get("random_latent_seed", config.get("seed", 0))),
    ))


def _policy_decision_agents(controller, num_agents: int) -> list[int]:
    return [int(agent) for agent in controller.last_policy_agents[:num_agents]]


def _anchor_sampling_metadata(controller, agent: int, frame: np.ndarray) -> dict:
    metadata = getattr(controller, "last_policy_metadata", {}).get(int(agent), {})
    latent = np.asarray(metadata.get("latent", ()), dtype=np.float32)
    termination_probability = float(metadata.get("termination_probability", 0.5))
    action_entropy = float(metadata.get("action_entropy", math.log(NUM_ACTIONS)))
    dynamic = np.asarray(frame[1], dtype=np.float32)
    congestion = float(np.clip(dynamic.sum() / max(dynamic.size, 1), 0.0, 1.0))
    uncertainty = 1.0 - abs(2.0 * termination_probability - 1.0)
    normalized_entropy = action_entropy / max(math.log(NUM_ACTIONS), 1e-6)
    priority = 0.4 * uncertainty + 0.3 * normalized_entropy + 0.3 * congestion
    return {
        "candidate_latent": latent,
        "termination_probability": termination_probability,
        "action_entropy": action_entropy,
        "local_congestion": congestion,
        "priority_score": float(priority),
    }


def _latent_cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0 or left.shape != right.shape:
        return 1.0
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 1.0
    return float(1.0 - np.clip(float(np.dot(left, right)) / denominator, -1.0, 1.0))


def _select_anchor_mixture(
    candidates: list[dict], count: int, rng: np.random.Generator,
    *, prioritized: bool,
) -> list[dict]:
    """Select 50% priority, 25% latent diversity, and 25% uniform anchors."""
    count = min(max(int(count), 0), len(candidates))
    if count == 0:
        return []
    if not prioritized:
        indices = rng.choice(len(candidates), size=count, replace=False)
        return [candidates[int(index)] for index in sorted(indices.tolist())]

    priority_count = count // 2
    diversity_count = count // 4
    selected: list[dict] = sorted(
        candidates, key=lambda item: float(item.get("priority_score", 0.0)), reverse=True,
    )[:priority_count]
    selected_ids = {id(item) for item in selected}
    remaining = [item for item in candidates if id(item) not in selected_ids]
    for _ in range(min(diversity_count, len(remaining))):
        if not selected:
            chosen_index = int(rng.integers(len(remaining)))
        else:
            chosen_index = max(
                range(len(remaining)),
                key=lambda index: min(
                    _latent_cosine_distance(
                        np.asarray(remaining[index].get("candidate_latent", ()), dtype=np.float32),
                        np.asarray(reference.get("candidate_latent", ()), dtype=np.float32),
                    )
                    for reference in selected
                ),
            )
        chosen = remaining.pop(chosen_index)
        selected.append(chosen)
    uniform_count = count - len(selected)
    if uniform_count > 0:
        indices = rng.choice(len(remaining), size=uniform_count, replace=False)
        selected.extend(remaining[int(index)] for index in indices.tolist())
    return selected


def _balanced_anchor_selection(
    anchors: list[dict], count: int, seed: int, sampling: str,
) -> list[dict]:
    """Balance density and jobs before applying the requested local mixture."""
    count = min(int(count), len(anchors))
    if count <= 0:
        return []
    rng = np.random.default_rng(int(seed))
    prioritized = str(sampling) == "stratified_priority"
    by_density: dict[int, dict[str, list[dict]]] = {}
    for anchor in anchors:
        density = int(anchor["num_agents"])
        job_key = str(anchor["job_key"])
        by_density.setdefault(density, {}).setdefault(job_key, []).append(anchor)
    densities = sorted(by_density)
    selected: list[dict] = []
    used: set[int] = set()
    base, remainder = divmod(count, len(densities))
    for density_index, density in enumerate(densities):
        density_target = base + int(density_index < remainder)
        jobs = sorted(by_density[density])
        job_base, job_remainder = divmod(density_target, len(jobs))
        for job_index, job_key in enumerate(jobs):
            target = job_base + int(job_index < job_remainder)
            chosen = _select_anchor_mixture(
                by_density[density][job_key], target, rng, prioritized=prioritized,
            )
            selected.extend(chosen)
            used.update(id(item) for item in chosen)
    if len(selected) < count:
        remaining = [anchor for anchor in anchors if id(anchor) not in used]
        selected.extend(_select_anchor_mixture(
            remaining, count - len(selected), rng, prioritized=prioritized,
        ))
    selected.sort(key=lambda item: int(item["candidate_order"]))
    return selected[:count]


def collect_online_anchors(
    config: dict, controller, episodes: int,
    max_anchors: int | None = None, seed_offset: int = 0,
    agent_counts: list[int] | None = None, sampling: str | None = None,
    scenario_start_offset: int = 0, scenario_count: int | None = None,
) -> list[dict]:
    """Roll out the frozen controller on train-window scenarios and snapshot
    anchor states at real policy-decision ticks.

    ``agent_counts`` restricts the rollout to a subset of densities (e.g.
    [32, 48, 64] for the generalization experiment); None keeps the full
    grid from the experiment config."""
    from .evaluation import _native_jobs
    from .pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
    from .pogema_data import _register_maps_once

    benchmark_root = Path(config["pogema"]["benchmark_root"])
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    steps = int((config.get("policy_il", {}) or {}).get(
        "steps", config["evaluation"]["steps"],
    ))
    train_scenarios = int(
        (config.get("policy_il", {}) or {}).get(
            "scenario_pool", config["data"].get("train_episodes", episodes),
        )
        if scenario_count is None else scenario_count
    )
    candidates = list(_native_jobs(
        config, start_offset=int(scenario_start_offset), count=train_scenarios,
        agent_counts=agent_counts,
    ))
    jobs = _sample_balanced_scenario_jobs(
        candidates, int(episodes), int(config.get("seed", 0)) + int(seed_offset),
    )
    policy_il = config.get("policy_il", {}) or {}
    progress = bool(policy_il.get("progress", True))
    sampling = str(sampling or policy_il.get("anchor_sampling", "random"))
    stop_when_full = sampling in {"early_stop", "prefix"}
    anchor_budget = int(max_anchors) if stop_when_full and max_anchors is not None else None
    max_anchors_per_tick = max(1, int(policy_il.get("max_anchors_per_tick", 4)))
    sampling_rng = np.random.default_rng(int(config.get("seed", 0)) + int(seed_offset))
    anchors: list[dict] = []
    job_iter = tqdm(jobs, desc="online rollout jobs", leave=False) if progress else jobs
    for job_index, (experiment, maps, scenario_index, scenario, num_agents) in enumerate(job_iter):
        _register_maps_once(registry, maps)
        starts = scenario["agents_xy"][:num_agents]
        target_streams = scenario["targets_xy"][:num_agents]
        targets = [stream[0] for stream in target_streams]
        env = wrap_global_guidance(create_env_base(Environment(
            name="Environment",
            size=_map_size(maps[scenario["map_name"]]),
            map_name=scenario["map_name"],
            agents_xy=starts,
            targets_xy=targets,
            possible_targets_xy=sorted({tuple(p) for stream in target_streams for p in stream}),
            num_agents=num_agents,
            max_episode_steps=steps,
            obs_radius=int(config["data"]["patch_radius"]),
            observation_type="POMAPF",
            collision_system="soft",
            on_target="restart",
            seed=int(scenario.get("seed", config["seed"])) + seed_offset + job_index,
            with_animation=False,
        )))
        observations, _ = env.reset()
        if hasattr(controller, "set_random_latent_seed"):
            controller.set_random_latent_seed(
                int(config.get("seed", 0)) + int(seed_offset) + int(job_index) * 10_007
            )
        controller.reset_states()
        controller.prepare(observations)
        streams = [obs["global_lifelong_targets_xy"] for obs in observations]
        exec_histories: list[list[np.ndarray]] = [[] for _ in range(num_agents)]
        exec_raw_histories: list[list[np.ndarray]] = [[] for _ in range(num_agents)]
        rewards = dones = info = None
        tick_iter = tqdm(
            range(steps), desc=f"online rollout ticks {job_index + 1}/{len(jobs)}",
            leave=False,
        ) if progress else range(steps)
        for tick in tick_iter:
            actions = controller.act(observations, rewards, dones, info)
            actual = [tuple(int(v) for v in p) for p in env.unwrapped.grid.get_agents_xy()]
            current_targets = [tuple(int(v) for v in obs["global_target_xy"]) for obs in observations]
            grid = np.asarray(observations[0]["global_obstacles"], dtype=np.uint8)
            for agent in range(num_agents):
                field = distance_field(grid, current_targets[agent])
                exec_histories[agent].append(
                    _agent_frame(grid, actual, current_targets, agent, int(config["data"]["patch_radius"]), field)
                )
                exec_raw_histories[agent].append(
                    _raw_distance_patch(field, actual[agent], int(config["data"]["patch_radius"]))
                )
            observations, rewards, terminated, truncated, info = env.step(actions)
            dones = [bool(a or b) for a, b in zip(terminated, truncated)]
            anchor_agents = _policy_decision_agents(controller, num_agents)
            if anchor_agents:
                tick_candidates = []
                for agent in anchor_agents:
                    frame = exec_histories[agent][-1]
                    tick_candidates.append({
                        "positions": actual,
                        "targets": current_targets,
                        "streams": streams,
                        "grid": grid,
                        "focal": agent,
                        "exec_frames": np.stack(exec_histories[agent], axis=0),
                        "exec_raw_distances": np.stack(exec_raw_histories[agent], axis=0),
                        "num_agents": int(num_agents),
                        "job_key": f"{experiment}:{scenario_index}:{num_agents}:{job_index}",
                        "group_key": f"{experiment}:{scenario_index}:{num_agents}:{job_index}:{tick}",
                        "tick": int(tick),
                        "candidate_order": int((job_index * steps + tick) * num_agents + agent),
                        **_anchor_sampling_metadata(controller, agent, frame),
                    })
                tick_selected = _select_anchor_mixture(
                    tick_candidates, max_anchors_per_tick, sampling_rng,
                    prioritized=sampling == "stratified_priority",
                )
                if anchor_budget is not None:
                    tick_selected = tick_selected[:max(anchor_budget - len(anchors), 0)]
                anchors.extend(tick_selected)
                if progress and hasattr(tick_iter, "set_postfix"):
                    tick_iter.set_postfix(anchors=len(anchors))
                if anchor_budget is not None and len(anchors) >= anchor_budget:
                    break
            if all(dones):
                break
        if anchor_budget is not None and len(anchors) >= anchor_budget:
            break
    if max_anchors is not None and len(anchors) > int(max_anchors):
        anchors = _balanced_anchor_selection(
            anchors, int(max_anchors), int(config.get("seed", 0)) + int(seed_offset), sampling,
        )
    return anchors


def _collect_online_anchor_job(args) -> list[dict]:
    (
        config, system_path, device_name, job_index, total_jobs, job,
        seed_offset, max_anchors, sampling,
    ) = args
    from .pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
    from .pogema_data import _register_maps_once

    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    benchmark_root = Path(config["pogema"]["benchmark_root"])
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    steps = int((config.get("policy_il", {}) or {}).get(
        "steps", config["evaluation"]["steps"],
    ))
    # Worker processes must not create their own tqdm bars: concurrent writes
    # make the console unreadable. The parent process owns the parallel
    # rollout progress bar in collect_online_anchors_parallel().
    progress = False
    policy_il = config.get("policy_il", {}) or {}
    stop_when_full = str(sampling) in {"early_stop", "prefix"}
    max_anchors_per_tick = max(1, int(policy_il.get("max_anchors_per_tick", 4)))
    sampling_rng = np.random.default_rng(
        int(config.get("seed", 0)) + int(seed_offset) + int(job_index) * 10_007
    )
    experiment, maps, scenario_index, scenario, num_agents = job
    _register_maps_once(registry, maps)
    starts = scenario["agents_xy"][:num_agents]
    target_streams = scenario["targets_xy"][:num_agents]
    targets = [stream[0] for stream in target_streams]
    env = wrap_global_guidance(create_env_base(Environment(
        name="Environment",
        size=_map_size(maps[scenario["map_name"]]),
        map_name=scenario["map_name"],
        agents_xy=starts,
        targets_xy=targets,
        possible_targets_xy=sorted({tuple(p) for stream in target_streams for p in stream}),
        num_agents=num_agents,
        max_episode_steps=steps,
        obs_radius=int(config["data"]["patch_radius"]),
        observation_type="POMAPF",
        collision_system="soft",
        on_target="restart",
        seed=int(scenario.get("seed", config["seed"])) + seed_offset + job_index,
        with_animation=False,
    )))
    controller = _make_controller(
        config, Path(system_path), device, inference_device=device,
        inference_threads=int(policy_il.get("rollout_inference_threads", 1)),
    )
    if hasattr(controller, "set_random_latent_seed"):
        controller.set_random_latent_seed(
            int(config.get("seed", 0)) + int(seed_offset) + int(job_index) * 10_007
        )
    observations, _ = env.reset()
    controller.reset_states()
    controller.prepare(observations)
    streams = [obs["global_lifelong_targets_xy"] for obs in observations]
    exec_histories: list[list[np.ndarray]] = [[] for _ in range(num_agents)]
    exec_raw_histories: list[list[np.ndarray]] = [[] for _ in range(num_agents)]
    anchors: list[dict] = []
    rewards = dones = info = None
    tick_iter = tqdm(
        range(steps), desc=f"online rollout ticks {job_index + 1}/{total_jobs}", leave=False,
    ) if progress else range(steps)
    for tick in tick_iter:
        actions = controller.act(observations, rewards, dones, info)
        actual = [tuple(int(v) for v in p) for p in env.unwrapped.grid.get_agents_xy()]
        current_targets = [tuple(int(v) for v in obs["global_target_xy"]) for obs in observations]
        grid = np.asarray(observations[0]["global_obstacles"], dtype=np.uint8)
        for agent in range(num_agents):
            field = distance_field(grid, current_targets[agent])
            exec_histories[agent].append(
                _agent_frame(grid, actual, current_targets, agent, int(config["data"]["patch_radius"]), field)
            )
            exec_raw_histories[agent].append(
                _raw_distance_patch(field, actual[agent], int(config["data"]["patch_radius"]))
            )
        observations, rewards, terminated, truncated, info = env.step(actions)
        dones = [bool(a or b) for a, b in zip(terminated, truncated)]
        anchor_agents = _policy_decision_agents(controller, num_agents)
        if anchor_agents:
            tick_candidates = []
            for agent in anchor_agents:
                frame = exec_histories[agent][-1]
                tick_candidates.append({
                    "positions": actual,
                    "targets": current_targets,
                    "streams": streams,
                    "grid": grid,
                    "focal": agent,
                    "exec_frames": np.stack(exec_histories[agent], axis=0),
                    "exec_raw_distances": np.stack(exec_raw_histories[agent], axis=0),
                    "num_agents": int(num_agents),
                    "job_key": f"{experiment}:{scenario_index}:{num_agents}:{job_index}",
                    "group_key": f"{experiment}:{scenario_index}:{num_agents}:{job_index}:{tick}",
                    "tick": int(tick),
                    "candidate_order": int((job_index * steps + tick) * num_agents + agent),
                    **_anchor_sampling_metadata(controller, agent, frame),
                })
            tick_selected = _select_anchor_mixture(
                tick_candidates, max_anchors_per_tick, sampling_rng,
                prioritized=str(sampling) == "stratified_priority",
            )
            if stop_when_full and max_anchors is not None:
                tick_selected = tick_selected[:max(int(max_anchors) - len(anchors), 0)]
            anchors.extend(tick_selected)
            if progress and hasattr(tick_iter, "set_postfix"):
                tick_iter.set_postfix(anchors=len(anchors))
            if stop_when_full and max_anchors is not None and len(anchors) >= int(max_anchors):
                break
        if all(dones):
            break
    return anchors


def collect_online_anchors_parallel(
    config: dict, system_path: Path, device: torch.device, episodes: int,
    max_anchors: int, seed_offset: int = 0,
    agent_counts: list[int] | None = None, workers: int = 1, sampling: str | None = None,
    scenario_start_offset: int = 0, scenario_count: int | None = None,
) -> list[dict]:
    """Parallel rollout over independent benchmark jobs."""
    from .evaluation import _native_jobs

    train_scenarios = int(
        (config.get("policy_il", {}) or {}).get(
            "scenario_pool", config["data"].get("train_episodes", episodes),
        )
        if scenario_count is None else scenario_count
    )
    candidates = list(_native_jobs(
        config, start_offset=int(scenario_start_offset), count=train_scenarios,
        agent_counts=agent_counts,
    ))
    if not candidates:
        return []
    jobs = _sample_balanced_scenario_jobs(
        candidates, int(episodes), int(config.get("seed", 0)) + int(seed_offset),
    )
    workers = max(1, min(int(workers), len(jobs)))
    policy_il = config.get("policy_il", {}) or {}
    sampling = str(sampling or policy_il.get("anchor_sampling", "random"))
    stop_when_full = sampling in {"early_stop", "prefix"}
    per_job_budget = max(1, math.ceil(int(max_anchors) / len(jobs))) if stop_when_full else None
    rollout_device = torch.device(str(
        policy_il.get("rollout_device", "cpu")
    ))
    if rollout_device.type != "cpu":
        raise ValueError("policy_il.rollout_device currently supports only 'cpu'")
    args = [
        (
            config, str(Path(system_path).resolve()), str(rollout_device), job_index, len(jobs), job,
            seed_offset, per_job_budget, sampling,
        )
        for job_index, job in enumerate(jobs)
    ]
    progress = bool(policy_il.get("progress", True))
    anchors: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result_iter = pool.map(_collect_online_anchor_job, args)
        if progress:
            result_iter = tqdm(result_iter, total=len(args), desc=f"online rollout jobs x{workers}", leave=False)
        for job_anchors in result_iter:
            anchors.extend(job_anchors)
    if len(anchors) > int(max_anchors):
        anchors = _balanced_anchor_selection(
            anchors, int(max_anchors),
            int(config.get("seed", 0)) + int(seed_offset), sampling,
        )
    return anchors


def _probe_controller(
    config: dict, controller, device: torch.device, max_steps: int,
) -> dict[str, float]:
    """Light per-iteration probe: one 32-agent validation episode."""
    from .evaluation import _native_jobs
    from .pogema_benchmark import _load_benchmark, _map_size, run_controller, wrap_global_guidance
    from .pogema_data import _register_maps_once

    benchmark_root = Path(config["pogema"]["benchmark_root"])
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    jobs = list(_native_jobs(config, count=1, agent_counts=[32]))
    if not jobs:
        return {}
    experiment, maps, scenario_index, scenario, num_agents = jobs[0]
    _register_maps_once(registry, maps)
    starts = scenario["agents_xy"][:num_agents]
    target_streams = scenario["targets_xy"][:num_agents]
    targets = [stream[0] for stream in target_streams]
    env = wrap_global_guidance(create_env_base(Environment(
        name="Environment",
        size=_map_size(maps[scenario["map_name"]]),
        map_name=scenario["map_name"],
        agents_xy=starts,
        targets_xy=targets,
        possible_targets_xy=sorted({tuple(p) for stream in target_streams for p in stream}),
        num_agents=num_agents,
        max_episode_steps=max_steps,
        obs_radius=int(config["data"]["patch_radius"]),
        observation_type="POMAPF",
        collision_system="soft",
        on_target="restart",
        seed=int(scenario.get("seed", config["seed"])),
        with_animation=False,
    )))
    metrics, _ = _run_probe_episode(env, controller, max_steps)
    return metrics


def _run_probe_episode(env, controller, max_steps: int) -> tuple[dict, dict]:
    from .pogema_benchmark import run_controller

    return run_controller(env, controller, max_steps)


def train_online_dual_online(
    system_path: Path, tokenizer_path: Path, policy_path: Path, data_dir: Path,
    run_dir: Path, method: str, data_cfg: dict, cfg: dict,
    device: torch.device, seed: int,
):
    """Outer loop that repeatedly calls decoder-rl and policy-il stages."""
    dual = cfg.get("dual", {}) or {}
    iterations = int(dual.get("iterations", 8))
    resume_from = int(dual.get("resume_from", 0))
    probe_every = int(dual.get("probe_every", 1))
    models_dir = run_dir / "models"
    metrics_dir = run_dir / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = _two_cnn_checkpoint_path(models_dir, method)
    history: list[dict] = []
    for iteration in range(resume_from + 1, iterations + 1):
        print(json.dumps({"stage": "train_online_dual", "iteration": iteration, "step": "decoder_rl"}))
        _, decoder_metrics = run_decoder_rl_stage(
            system_path, tokenizer_path, policy_path, data_dir, run_dir, method,
            data_cfg, cfg, device, seed + iteration,
        )
        print(json.dumps({"stage": "train_online_dual", "iteration": iteration, "step": "policy_il"}))
        checkpoint_path, policy_metrics = run_policy_il_stage(
            system_path, tokenizer_path, policy_path, data_dir, run_dir, method,
            data_cfg, cfg, device, seed + iteration,
        )
        row = {
            "iteration": iteration,
            **{
                (k if k.startswith("decoder_") else f"decoder_{k}"): v
                for k, v in decoder_metrics.items()
                if k not in {"method", "architecture"}
            },
            **{f"policy_{k}": v for k, v in policy_metrics.items() if k not in {"method", "architecture"}},
        }
        if probe_every and iteration % probe_every == 0:
            controller = _make_controller(cfg, checkpoint_path, device)
            probe = _probe_controller(cfg, controller, device, int(cfg["evaluation"]["steps"]))
            row.update({f"probe_{k}": v for k, v in probe.items()})
        history.append(row)
        _save_system(
            *load_online_dual(str(checkpoint_path.resolve()), device),
            models_dir / f"online_dual_action_il_{method}_iter{iteration:02d}.pt",
        )
        print(json.dumps({
            "stage": "train_online_dual", "iteration": iteration,
            "decoder_loss": row.get("decoder_loss", 0.0),
            "decoder_reward_score": row.get("decoder_reward_score", 0.0),
            "decoder_goal_completion": row.get("decoder_goal_completion_rate", 0.0),
            "decoder_progress": row.get("decoder_progress_reward", 0.0),
            "decoder_invalid_static": row.get("decoder_invalid_static_rate", 0.0),
            "decoder_dynamic_blocked": row.get("decoder_dynamic_block_rate", 0.0),
            "decoder_latent_consistency_kl": row.get("decoder_latent_consistency_kl", 0.0),
            "decoder_tick_progress_reward": row.get("decoder_tick_progress_reward", 0.0),
            "policy_behavior_action_loss": row.get(
                "policy_behavior_action_loss", 0.0,
            ),
            "policy_termination_duration_loss": row.get(
                "policy_termination_duration_loss", 0.0,
            ),
            "throughput": row.get("probe_avg_throughput", None),
            "static_rejections": row.get("probe_token_static_rejections", None),
            "reservation_rejections": row.get("probe_token_reservation_rejections", None),
        }))
    result = {
        "method": method, "architecture": "online_dual_two_cnn_gaussian",
        "frozen": "decoder backbone,decoder branch,tokenizer twin during policy IL",
        "history": history,
    }
    (metrics_dir / f"online_dual_{method}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return checkpoint_path, result


def run_decoder_rl_stage(
    system_path: Path, tokenizer_path: Path, policy_path: Path,
    data_dir: Path, run_dir: Path, method: str, data_cfg: dict, cfg: dict,
    device: torch.device, seed: int,
) -> tuple[Path, dict]:
    """Run only the real-environment decoder actor-critic stage."""
    seed_everything(seed + 5)
    del data_dir, data_cfg

    models_dir = run_dir / "models"
    metrics_dir = run_dir / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = _two_cnn_checkpoint_path(models_dir, method)

    system_path = Path(system_path)
    if checkpoint_path.exists():
        system, twin = load_online_dual(str(checkpoint_path.resolve()), device)
    elif system_path.exists():
        loaded = _load_two_cnn_or_none(system_path, device)
        if loaded is None:
            twin = load_dynamic_tokenizer(str(Path(tokenizer_path).resolve()), device)
            policy = load_dynamic_policy(str(Path(policy_path).resolve()), device)
            system = OnlineDualToken(twin, policy).to(device).eval()
        else:
            system, twin = loaded
    else:
        twin = load_dynamic_tokenizer(str(Path(tokenizer_path).resolve()), device)
        policy = load_dynamic_policy(str(Path(policy_path).resolve()), device)
        system = OnlineDualToken(twin, policy).to(device).eval()
        system_path.parent.mkdir(parents=True, exist_ok=True)
        _save_system(system, twin, system_path)
    _save_system(system, twin, checkpoint_path)
    metrics = _environment_decoder_rl_update(system, twin, cfg, device, seed)
    system.to(device).eval()
    _save_system(system, twin, checkpoint_path)
    _save_system(system, twin, models_dir / "online_dual_online.pt")
    result = {
        "method": method,
        "architecture": "online_dual_two_cnn_gaussian",
        **metrics,
    }
    (metrics_dir / f"decoder_rl_{method}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint_path, result


def run_policy_il_stage(
    system_path: Path, tokenizer_path: Path, policy_path: Path,
    data_dir: Path, run_dir: Path, method: str, data_cfg: dict, cfg: dict,
    device: torch.device, seed: int,
) -> tuple[Path, dict]:
    """Run only online-dual policy imitation from RHCR branch labels."""
    seed_everything(seed + 7)
    policy_il = cfg.get("policy_il", {}) or {}
    rollout_workers = int(policy_il.get("rollout_workers", 1))
    rollout_episodes = int(policy_il.get(
        "rollout_jobs_per_iteration", policy_il.get("rollout_episodes", rollout_workers),
    ))
    anchors_per_iteration = int(policy_il.get("anchors_per_iteration", 64))
    validation_jobs = int(policy_il.get("validation_jobs", min(rollout_episodes, 8)))
    validation_anchors_count = int(policy_il.get(
        "validation_anchors", min(anchors_per_iteration, 256),
    ))
    validation_scenario_count = int(policy_il.get(
        "validation_scenario_pool", data_cfg.get("val_episodes", validation_jobs),
    ))
    validation_start_offset = int(policy_il.get(
        "validation_start_offset",
        policy_il.get("scenario_pool", data_cfg.get("train_episodes", rollout_episodes)),
    ))
    if min(validation_jobs, validation_anchors_count, validation_scenario_count) <= 0:
        raise ValueError(
            "policy_il validation_jobs, validation_anchors, and validation_scenario_pool "
            "must be positive"
        )
    branch_horizon = int(policy_il.get("branch_horizon", 24))
    policy_max_epochs = int(policy_il.get("policy_max_epochs",  1))
    policy_min_epochs = int(policy_il.get("policy_min_epochs", 1))
    policy_patience = int(policy_il.get("policy_patience", 2))
    policy_min_delta = float(policy_il.get("policy_min_delta", 1e-4))
    batch_size = int(policy_il.get("batch_size", 16))
    branch_workers = int(policy_il.get("branch_workers", 0))
    anchor_sampling = str(policy_il.get("anchor_sampling", "random"))
    high_learning_rate = float(policy_il.get("high_learning_rate", policy_il.get("learning_rate", 3e-4)))
    imitation_kwargs = {
        "behavior_action_weight": float(policy_il.get("behavior_action_weight", 1.0)),
        "termination_duration_weight": float(policy_il.get("termination_duration_weight", 0.1)),
        "stop_threshold": float(policy_il.get("stop_threshold", 0.5)),
    }
    for name in ("behavior_action_weight", "termination_duration_weight"):
        if imitation_kwargs[name] < 0:
            raise ValueError(f"policy_il.{name} must be non-negative")
    if not 0.0 < imitation_kwargs["stop_threshold"] < 1.0:
        raise ValueError("policy_il.stop_threshold must be between 0 and 1")
    event_min_len = int(data_cfg.get("event_min_len", 3))
    radius = int(data_cfg.get("patch_radius", 5))

    models_dir = run_dir / "models"
    metrics_dir = run_dir / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = _two_cnn_checkpoint_path(models_dir, method)

    system_path = Path(system_path)
    if checkpoint_path.exists():
        system, twin = load_online_dual(str(checkpoint_path.resolve()), device)
    elif system_path.exists():
        loaded = _load_two_cnn_or_none(system_path, device)
        if loaded is None:
            twin = load_dynamic_tokenizer(str(Path(tokenizer_path).resolve()), device)
            policy = load_dynamic_policy(str(Path(policy_path).resolve()), device)
            system = OnlineDualToken(twin, policy).to(device).eval()
        else:
            system, twin = loaded
    else:
        twin = load_dynamic_tokenizer(str(Path(tokenizer_path).resolve()), device)
        policy = load_dynamic_policy(str(Path(policy_path).resolve()), device)
        system = OnlineDualToken(twin, policy).to(device).eval()
        system_path.parent.mkdir(parents=True, exist_ok=True)
        _save_system(system, twin, system_path)
    _freeze_policy_il(system, False)
    twin.to(device).eval()
    for parameter in twin.parameters():
        parameter.requires_grad_(False)
    trainable = [p for p in system.parameters() if p.requires_grad]
    policy_backbone_parameters = [
        parameter for name, parameter in system.named_parameters()
        if parameter.requires_grad and name.startswith("policy_backbone.")
    ]
    policy_head_parameters = [
        parameter for name, parameter in system.named_parameters()
        if parameter.requires_grad and not name.startswith("policy_backbone.")
    ]
    policy_backbone_learning_rate = float(policy_il.get(
        "policy_backbone_learning_rate", high_learning_rate * 0.1,
    ))
    optimizer_groups = []
    if policy_backbone_parameters:
        optimizer_groups.append({
            "params": policy_backbone_parameters,
            "lr": policy_backbone_learning_rate,
        })
    if policy_head_parameters:
        optimizer_groups.append({"params": policy_head_parameters, "lr": high_learning_rate})
    optimizer = torch.optim.AdamW(optimizer_groups)
    metric_names = (
        "loss", "behavior_action_loss", "termination_duration_loss",
        "action_accuracy", "first_action_accuracy", "exact_segment_accuracy",
        "endpoint_accuracy", "predicted_termination_rate", "expert_termination_rate",
        "predicted_mean_duration", "expert_mean_duration",
        "early_termination_rate", "late_termination_rate",
    )
    last_metrics = {name: 0.0 for name in metric_names}
    last_metrics.update({f"val_{name}": 0.0 for name in metric_names})
    last_metrics["epochs"] = 0.0
    anchors: list[dict] = []
    branches: list[dict] = []

    # Build validation data exactly once from a disjoint scenario window and
    # the pre-IL policy snapshot. Every epoch is therefore compared on the
    # same anchors, RHCR branches, frames, actions, and posterior latents.
    system.to(device).eval()
    _save_system(system, twin, checkpoint_path)
    validation_seed = int(seed) + 90_000_000
    validation_agent_counts = policy_il.get(
        "validation_agent_counts", policy_il.get("rollout_agent_counts"),
    )
    if rollout_workers > 1:
        validation_anchors = collect_online_anchors_parallel(
            cfg, checkpoint_path, device, validation_jobs,
            max_anchors=validation_anchors_count, seed_offset=validation_seed,
            agent_counts=validation_agent_counts, workers=rollout_workers,
            sampling="random", scenario_start_offset=validation_start_offset,
            scenario_count=validation_scenario_count,
        )
    else:
        validation_controller = _make_controller(cfg, checkpoint_path, device)
        validation_anchors = collect_online_anchors(
            cfg, validation_controller, validation_jobs,
            max_anchors=validation_anchors_count, seed_offset=validation_seed,
            agent_counts=validation_agent_counts, sampling="random",
            scenario_start_offset=validation_start_offset,
            scenario_count=validation_scenario_count,
        )
    if not validation_anchors:
        raise RuntimeError("no fixed validation anchors collected for policy IL")
    validation_branches = build_expert_branches(
        validation_anchors, branch_horizon, event_min_len, radius, device, twin,
        workers=branch_workers, progress=bool(policy_il.get("progress", True)),
    )
    if not validation_branches:
        raise RuntimeError("no fixed validation branches generated for policy IL")

    epoch_zero_validation = _evaluate_policy_il_branches(
        system, validation_branches, batch_size, device, imitation_kwargs,
        epsilon_seed=validation_seed + 1,
    )
    last_metrics.update({
        f"val_{name}": value for name, value in epoch_zero_validation.items()
    })
    best_loss, stale = epoch_zero_validation["loss"], 0
    best_trainable_state = {
        name: parameter.detach().clone()
        for name, parameter in system.named_parameters()
        if parameter.requires_grad
    }
    best_metrics = dict(last_metrics)
    print(json.dumps({
        "stage": "policy_il", "epoch": 0,
        "val_loss": epoch_zero_validation["loss"],
        "val_behavior_action_loss": epoch_zero_validation["behavior_action_loss"],
        "val_termination_duration_loss": epoch_zero_validation["termination_duration_loss"],
        "val_action_accuracy": epoch_zero_validation["action_accuracy"],
        "val_predicted_mean_duration": epoch_zero_validation["predicted_mean_duration"],
    }))
    max_epochs = policy_max_epochs
    for epoch in range(1, max_epochs + 1):
        # Sample from the policy produced by the previous epoch. Parallel
        # workers load this checkpoint; the single-worker path constructs a
        # fresh controller from the same snapshot.
        system.to(device).eval()
        _save_system(system, twin, checkpoint_path)
        epoch_seed = int(seed) + epoch * 100_000
        if rollout_workers > 1:
            anchors = collect_online_anchors_parallel(
                cfg, checkpoint_path, device, rollout_episodes,
                max_anchors=anchors_per_iteration, seed_offset=epoch_seed,
                agent_counts=policy_il.get("rollout_agent_counts"),
                workers=rollout_workers, sampling=anchor_sampling,
            )
        else:
            controller = _make_controller(cfg, checkpoint_path, device)
            anchors = collect_online_anchors(
                cfg, controller, rollout_episodes,
                max_anchors=anchors_per_iteration, seed_offset=epoch_seed,
                agent_counts=policy_il.get("rollout_agent_counts"),
                sampling=anchor_sampling,
            )
        if not anchors:
            raise RuntimeError(f"no anchors collected for policy IL epoch {epoch}")
        branches = build_expert_branches(
            anchors, branch_horizon, event_min_len, radius, device, twin,
            workers=branch_workers, progress=bool(policy_il.get("progress", True)),
        )
        if not branches:
            raise RuntimeError(f"no expert branches generated for policy IL epoch {epoch}")

        system.train()
        system.decoder_backbone.eval()
        system.latent_decoder.eval()
        twin.eval()
        totals = {name: 0.0 for name in metric_names}
        steps = 0
        indices = torch.randperm(len(branches))
        for lo in range(0, len(branches), batch_size):
            mini = _stack_branches([branches[index] for index in indices[lo : lo + batch_size]], device)
            optimizer.zero_grad(set_to_none=True)
            out = system.action_imitation_unroll(
                mini["frames"], mini["actions"],
                mini["termination"], mini["covered"], mini["segment_starts"],
                mini["segment_lengths"], **imitation_kwargs,
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimizer.step()
            for name in totals:
                totals[name] += float(out[name].detach())
            steps += 1
        last_metrics = {name: value / max(steps, 1) for name, value in totals.items()}
        validation_metrics = _evaluate_policy_il_branches(
            system, validation_branches, batch_size, device, imitation_kwargs,
            epsilon_seed=validation_seed + 1,
        )
        last_metrics.update({f"val_{name}": value for name, value in validation_metrics.items()})
        last_metrics["epochs"] = float(epoch)
        print(json.dumps({
            "stage": "policy_il", "epoch": epoch,
            "behavior_action_loss": last_metrics["behavior_action_loss"],
            "termination_duration_loss": last_metrics["termination_duration_loss"],
            "action_accuracy": last_metrics["action_accuracy"],
            "predicted_mean_duration": last_metrics["predicted_mean_duration"],
            "val_loss": last_metrics["val_loss"],
            "val_behavior_action_loss": last_metrics["val_behavior_action_loss"],
            "val_termination_duration_loss": last_metrics["val_termination_duration_loss"],
            "val_action_accuracy": last_metrics["val_action_accuracy"],
            "val_predicted_mean_duration": last_metrics["val_predicted_mean_duration"],
        }))
        if last_metrics["val_loss"] < best_loss - policy_min_delta:
            best_loss, stale = last_metrics["val_loss"], 0
            with torch.no_grad():
                best_trainable_state = {
                    name: parameter.detach().clone()
                    for name, parameter in system.named_parameters()
                    if parameter.requires_grad
                }
            best_metrics = dict(last_metrics)
        else:
            stale += 1
        if epoch >= policy_min_epochs and policy_patience > 0 and stale >= policy_patience:
            break

    system.to(device).eval()
    if best_trainable_state is not None:
        with torch.no_grad():
            for name, parameter in system.named_parameters():
                if name in best_trainable_state:
                    parameter.copy_(best_trainable_state[name].to(parameter.device))
        last_metrics = best_metrics
    _save_system(system, twin, checkpoint_path)
    _save_system(system, twin, models_dir / "online_dual_online.pt")
    anchor_group_counts: dict[str, int] = {}
    for anchor in anchors:
        key = str(anchor.get("group_key", "unknown"))
        anchor_group_counts[key] = anchor_group_counts.get(key, 0) + 1
    result = {
        "method": method,
        "architecture": "online_dual_two_cnn_gaussian",
        "n_anchors": len(anchors),
        "n_segments": sum(branch["n_segments"] for branch in branches),
        "n_anchor_groups": len(anchor_group_counts),
        "mean_anchors_per_group": (
            len(anchors) / max(len(anchor_group_counts), 1)
        ),
        "anchor_density_counts": {
            str(density): sum(int(anchor.get("num_agents", -1)) == density for anchor in anchors)
            for density in sorted({int(anchor.get("num_agents", -1)) for anchor in anchors})
        },
        "mean_anchor_priority": float(np.mean([
            float(anchor.get("priority_score", 0.0)) for anchor in anchors
        ])) if anchors else 0.0,
        "rhcr_calls": len(anchor_group_counts),
        "n_validation_anchors": len(validation_anchors),
        "n_validation_segments": sum(
            branch["n_segments"] for branch in validation_branches
        ),
        "completed_epochs": int(epoch),
        "best_epoch": int(last_metrics["epochs"]),
        "validation_loss_improvement_vs_epoch0": (
            float(epoch_zero_validation["loss"])
            - float(last_metrics["val_loss"])
        ),
        **last_metrics,
    }
    (metrics_dir / f"policy_il_{method}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint_path, result
