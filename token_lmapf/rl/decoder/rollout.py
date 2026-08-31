from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ...core.constants import WAIT, apply_action
from ...models.policy_models import load_policy_rl_checkpoint
from ..share.multi_env import RolloutMultiEnv, sample_categorical_by_env
from ..share.runtime import (
    _cached_distance_field,
    _configure_rollout_worker,
    _decoder_rl_agent_frames_vectorized,
    _decoder_rl_reservation_pibt_actions,
    configured_collision_handling,
    load_rollout_distance_fields,
)


def _decoder_rl_execution_terms(
    grid: np.ndarray,
    positions: list[tuple[int, int]],
    actions: torch.Tensor,
    next_positions: list[tuple[int, int]],
    env_rewards,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure proposal validity and realized blocking after ``env.step``."""
    invalid_static = np.zeros(len(positions), dtype=np.bool_)
    dynamic_blocked = np.zeros(len(positions), dtype=np.bool_)
    completed = np.asarray(env_rewards, dtype=np.float32) > 0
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
    device = actions.device
    return (
        torch.from_numpy(invalid_static).to(device),
        torch.from_numpy(dynamic_blocked).to(device),
        torch.from_numpy(completed).to(device),
    )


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


def _decoder_rl_latent_reencoding_mse(
    twin,
    contexts: torch.Tensor,
    spatial: torch.Tensor,
    action_chunks: list[list[int]],
    issued_latents: torch.Tensor,
) -> torch.Tensor:
    """Return MSE between the proposed action prefix and issued latent."""
    if not action_chunks or len(action_chunks) != int(contexts.shape[0]):
        raise ValueError("latent re-encoding requires one non-empty action chunk per context")
    if spatial.shape[0] != contexts.shape[0]:
        raise ValueError("latent re-encoding requires one spatial feature per context")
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
        encoded_latent = twin.intent_encoder(
            contexts, spatial, actions, lengths,
        )
    return (encoded_latent - issued_latents).square().mean(-1)


def _decoder_rl_tick_consistency_reward(
    previous_mse: torch.Tensor,
    current_mse: torch.Tensor,
    first_prefix: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    """Return telescoping prefix-consistency shaping rewards."""
    return float(weight) * torch.where(
        first_prefix,
        -current_mse,
        previous_mse - current_mse,
    )


def _decoder_rl_segment_consistency_reward(
    final_mse: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    """Return the terminal consistency reward for completed segments."""
    return -float(weight) * final_mse


def _decoder_rl_finish_progress_interval(
    accumulated: float,
    entry_distance: float | None,
    end_distance: float | None,
) -> float:
    """Close one same-goal interval without comparing different goals."""
    if entry_distance is None or end_distance is None:
        return float(accumulated)
    return float(accumulated) + float(entry_distance) - float(end_distance)

def _decoder_rl_rollout_job(payload: dict) -> dict:
    """CPU worker: collect one real-environment trajectory from an epoch snapshot."""
    cfg = payload["cfg"]
    seeds = [int(seed) for seed in payload["seeds"]]
    device = torch.device(str(payload.get("device", "cpu")))
    _configure_rollout_worker(seeds[0])
    system, twin = load_policy_rl_checkpoint(str(payload["checkpoint"]), device)
    assert twin is not None
    system.eval(); twin.eval()
    action_generators = [
        torch.Generator(device=device).manual_seed(seed)
        for seed in seeds
    ]

    decoder_cfg = cfg.get("decoder_rl", {}) or {}
    max_token_len = int(decoder_cfg.get("max_token_len", system.tokenizer_config.max_len))
    if max_token_len > int(system.tokenizer_config.max_len):
        raise ValueError(
            f"decoder_rl.max_token_len={max_token_len} exceeds tokenizer max_len={system.tokenizer_config.max_len}"
        )
    stop_threshold = float(decoder_cfg.get("stop_threshold", 0.5))
    goal_weight = float(decoder_cfg.get("goal_completion_weight", 1.0))
    invalid_penalty = float(decoder_cfg.get("invalid_static_penalty", 1.0))
    dynamic_block_penalty = float(decoder_cfg.get("dynamic_block_penalty", 0.25))
    tick_consistency_weight = float(decoder_cfg["tick_consistency_weight"])
    segment_consistency_weight = float(decoder_cfg["segment_consistency_weight"])
    collision_handling = configured_collision_handling(cfg)
    radius = int(cfg["data"].get("patch_radius", 5))
    max_steps = int(decoder_cfg.get("rollout_steps", cfg["evaluation"]["steps"]))

    multi_env = RolloutMultiEnv(cfg, payload["jobs"], seeds, max_steps, radius)
    distance_fields = [
        load_rollout_distance_fields(Path(path))
        for path in payload["distance_fields"]
    ]
    num_agents = multi_env.total_agents
    h = l = twin_hidden = None
    active_latents = torch.zeros(
        num_agents, system.tokenizer_config.latent_dim, device=device,
    )
    active_policy_latents = torch.zeros_like(active_latents)
    initialized = torch.zeros(num_agents, device=device, dtype=torch.bool)
    active_ages = torch.zeros(num_agents, device=device, dtype=torch.long)
    safety_reissue = torch.zeros(num_agents, device=device, dtype=torch.bool)
    policy_tokens = 0
    duration_sum = 0.0
    duration_count = 0
    segment_count = 0
    tick_consistency_mse_total = 0.0
    segment_consistency_mse_total = 0.0
    tick_consistency_reward_total = 0.0
    segment_consistency_reward_total = 0.0
    segment_contexts = torch.zeros(
        num_agents, system.tokenizer_config.hidden_dim, device=device,
    )
    segment_spatial = torch.zeros(
        num_agents, system.tokenizer_config.hidden_dim, 3, 3, device=device,
    )
    segment_proposals: list[list[int]] = [[] for _ in range(num_agents)]
    segment_goals: list[tuple[int, int] | None] = [None] * num_agents
    segment_entry_distances: list[float | None] = [None] * num_agents
    segment_progress = [0.0] * num_agents
    segment_goal_completions = [0.0] * num_agents
    segment_invalid = [0.0] * num_agents
    segment_blocked = [0.0] * num_agents
    previous_consistency_mse = torch.zeros(num_agents, device=device)
    task_start_ticks = [0] * num_agents
    trajectory = {
        "frames": [], "latents": [],
        "actions": [], "rewards": [], "dones": [],
        "old_log_probs": [], "old_values": [], "low_inputs": [],
        "centralized_contexts": [],
    }
    reward_total = 0.0
    latent_sample_std_total = 0.0
    progress_total = invalid_total = blocked_total = goals_total = 0.0
    distance_limit = int(np.iinfo(np.int32).max)
    agent_env_index = np.empty(num_agents, dtype=np.int32)
    for env_index, item in enumerate(multi_env.items):
        agent_env_index[item.agent_slice] = env_index

    def distance_at(
        agent: int, position: tuple[int, int], goal: tuple[int, int],
    ) -> float | None:
        env_index = int(agent_env_index[agent])
        value = int(_cached_distance_field(
            distance_fields[env_index], multi_env.items[env_index].grid, goal,
        )[position])
        return None if value >= distance_limit else float(value)

    def close_segments(rows: list[int], end_positions: list[tuple[int, int]]) -> None:
        nonlocal duration_sum, duration_count, segment_count
        nonlocal reward_total, segment_consistency_mse_total
        nonlocal segment_consistency_reward_total
        nonlocal progress_total, invalid_total, blocked_total, goals_total
        if not rows:
            return
        completed_progress = []
        for agent in rows:
            delta = float(segment_progress[agent])
            goal = segment_goals[agent]
            end_distance = distance_at(agent, end_positions[agent], goal) if goal is not None else None
            entry_distance = segment_entry_distances[agent]
            delta = _decoder_rl_finish_progress_interval(
                delta, entry_distance, end_distance,
            )
            completed_progress.append(delta)
        completed_goals = sum(segment_goal_completions[a] for a in rows)
        invalid_actions = sum(segment_invalid[a] for a in rows)
        blocked_actions = sum(segment_blocked[a] for a in rows)
        row_indices = torch.tensor(rows, device=device, dtype=torch.long)
        final_consistency_mse = previous_consistency_mse.index_select(0, row_indices)
        segment_consistency_reward = _decoder_rl_segment_consistency_reward(
            final_consistency_mse,
            segment_consistency_weight,
        )
        last_tick_reward = trajectory["rewards"][-1]
        for local_row, agent in enumerate(rows):
            last_tick_reward[agent] += segment_consistency_reward[local_row].cpu()
        segment_reward_sum = float(segment_consistency_reward.sum())
        reward_total += segment_reward_sum
        segment_consistency_reward_total += segment_reward_sum
        segment_consistency_mse_total += float(final_consistency_mse.sum())
        for agent in rows:
            duration_sum += float(len(segment_proposals[agent]))
            duration_count += 1
            segment_proposals[agent] = []
            segment_goals[agent] = None
            segment_entry_distances[agent] = None
            segment_progress[agent] = 0.0
            segment_goal_completions[agent] = 0.0
            segment_invalid[agent] = 0.0
            segment_blocked[agent] = 0.0
            previous_consistency_mse[agent] = 0.0
        count = len(rows)
        segment_count += count
        progress_total += sum(completed_progress)
        invalid_total += invalid_actions
        blocked_total += blocked_actions
        goals_total += completed_goals

    for tick in range(max_steps):
        positions_by_env, goals_by_env = multi_env.positions_and_goals()
        positions = multi_env.flatten(positions_by_env)
        goals = multi_env.flatten(goals_by_env)
        frames_np = np.concatenate([
            _decoder_rl_agent_frames_vectorized(
                item.grid, positions_by_env[env_index], goals_by_env[env_index],
                radius, distance_fields[env_index],
            )
            for env_index, item in enumerate(multi_env.items)
        ], axis=0)
        frames = torch.from_numpy(frames_np).to(device)
        with torch.no_grad():
            twin_hidden, twin_spatial = twin.shared_context(
                frames[:, :1], frames[:, 1:2], frames[:, 2:3], twin_hidden,
            )
            policy_spatial = system.policy_backbone(frames)
            decoder_spatial = system.decoder_backbone(frames)
            policy_pooled = policy_spatial.mean(dim=(2, 3))
            decoder_pooled = decoder_spatial.mean(dim=(2, 3))
            h = system.gru_h(
                policy_pooled, torch.zeros_like(policy_pooled) if h is None else h,
            )
            termination = system.termination_logits(
                h,
                active_latents,
                active_ages.to(h.dtype) / float(max_token_len),
            )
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
                mean, std = system.issue_latent_stats(h, policy_spatial, new_rows)
                noise = torch.stack([
                    torch.randn(
                        std.shape[1],
                        generator=action_generators[int(agent_env_index[int(row)])],
                        device=device,
                    )
                    for row in row_list
                ])
                issued_latents = (mean + std * noise).detach()
                latent_sample_std_total += float((std * noise).std(dim=-1).sum())
                active_latents.index_copy_(
                    0, new_rows, issued_latents,
                )
                active_policy_latents.index_copy_(0, new_rows, issued_latents)
                segment_contexts.index_copy_(
                    0, new_rows, twin_hidden.index_select(0, new_rows).detach(),
                )
                segment_spatial.index_copy_(
                    0, new_rows, twin_spatial.index_select(0, new_rows).detach(),
                )
                initialized.index_fill_(0, new_rows, True)
                active_ages.index_fill_(0, new_rows, 0)
                safety_reissue.index_fill_(0, new_rows, False)
                for agent in row_list:
                    segment_goals[agent] = goals[agent]
                    segment_entry_distances[agent] = distance_at(
                        agent, positions[agent], goals[agent],
                    )
                policy_tokens += int(new_rows.numel())

            logits = system.decode(decoder_spatial, active_latents, l)
            distribution = torch.distributions.Categorical(logits=logits)
            actions_t = sample_categorical_by_env(
                logits,
                [item.agent_slice for item in multi_env.items],
                action_generators,
            )
            old_log_probs = distribution.log_prob(actions_t)
            centralized_context = torch.cat([
                system.centralized_decoder_context(
                    active_latents[item.agent_slice], l[item.agent_slice],
                )
                for item in multi_env.items
            ])
            old_values = system.centralized_decoder_value(
                active_latents, l, centralized_context,
            )

        proposed_actions = [int(action) for action in actions_t.tolist()]
        environment_actions = []
        safety_interventions: set[int] = set()
        if collision_handling == "reservation_pibt":
            for env_index, item in enumerate(multi_env.items):
                sl = item.agent_slice
                applied, local_interventions = _decoder_rl_reservation_pibt_actions(
                    item.grid, distance_fields[env_index],
                    positions_by_env[env_index], goals_by_env[env_index],
                    proposed_actions[sl], task_start_ticks[sl], tick,
                )
                environment_actions.extend(applied)
                safety_interventions.update(
                    sl.start + agent for agent in local_interventions
                )
        else:
            environment_actions = proposed_actions
        # PPO and latent re-encoding both use the decoder proposal. The safety
        # executor only changes the environment transition.
        rewards_by_env, terminated_by_env, truncated_by_env = multi_env.step(
            environment_actions
        )
        if safety_interventions:
            safety_reissue.index_fill_(
                0,
                torch.tensor(sorted(safety_interventions), device=device, dtype=torch.long),
                True,
            )
        next_positions_by_env, next_goals_by_env = multi_env.positions_and_goals()
        next_positions = multi_env.flatten(next_positions_by_env)
        next_goals = multi_env.flatten(next_goals_by_env)
        invalid_rows = []
        blocked_rows = []
        completed_rows = []
        for env_index, item in enumerate(multi_env.items):
            sl = item.agent_slice
            row = _decoder_rl_execution_terms(
                item.grid, positions_by_env[env_index], actions_t[sl],
                next_positions_by_env[env_index], rewards_by_env[env_index],
            )
            invalid_rows.append(row[0])
            blocked_rows.append(row[1])
            completed_rows.append(row[2])
        invalid = torch.cat(invalid_rows)
        blocked = torch.cat(blocked_rows)
        completed = torch.cat(completed_rows)
        for agent in range(num_agents):
            segment_proposals[agent].append(proposed_actions[agent])
        consistency = _decoder_rl_latent_reencoding_mse(
            twin, segment_contexts, segment_spatial, segment_proposals,
            active_policy_latents,
        )
        first_prefix = torch.tensor(
            [len(proposals) == 1 for proposals in segment_proposals],
            device=device,
            dtype=torch.bool,
        )
        tick_consistency_reward = _decoder_rl_tick_consistency_reward(
            previous_consistency_mse,
            consistency,
            first_prefix,
            tick_consistency_weight,
        )
        reward = (
            tick_consistency_reward
            + float(goal_weight) * completed.float()
            - float(invalid_penalty) * invalid.float()
            - float(dynamic_block_penalty) * blocked.float()
        )
        tick_consistency_mse_total += float(consistency.sum())
        tick_consistency_reward_total += float(tick_consistency_reward.sum())
        previous_consistency_mse.copy_(consistency)
        for agent in range(num_agents):
            segment_invalid[agent] += float(invalid[agent])
            segment_blocked[agent] += float(blocked[agent])
            if bool(completed[agent]):
                task_start_ticks[agent] = tick + 1
                old_end_distance = distance_at(
                    agent, next_positions[agent], goals[agent],
                )
                entry_distance = segment_entry_distances[agent]
                segment_progress[agent] = _decoder_rl_finish_progress_interval(
                    segment_progress[agent], entry_distance, old_end_distance,
                )
                segment_goal_completions[agent] += 1.0
                segment_goals[agent] = next_goals[agent]
                segment_entry_distances[agent] = distance_at(
                    agent, next_positions[agent], next_goals[agent],
                )

        trajectory["frames"].append(frames.cpu().to(torch.float16))
        trajectory["latents"].append(active_latents.detach().cpu().clone())
        trajectory["actions"].append(actions_t.cpu())
        trajectory["rewards"].append(reward.cpu())
        trajectory["old_log_probs"].append(old_log_probs.cpu())
        trajectory["old_values"].append(old_values.cpu())
        trajectory["low_inputs"].append(low_input.cpu())
        trajectory["centralized_contexts"].append(centralized_context.cpu())
        tick_reward_sum = float(reward.sum())
        reward_total += tick_reward_sum
        terminated = multi_env.flatten(terminated_by_env)
        truncated = multi_env.flatten(truncated_by_env)
        dones = torch.tensor(
            [bool(a or b) for a, b in zip(terminated, truncated)],
            dtype=torch.bool,
        )
        trajectory["dones"].append(dones)
        active_ages += 1
        h = h.detach(); l = l.detach(); twin_hidden = twin_hidden.detach()
    final_positions = multi_env.flatten(multi_env.positions_and_goals()[0])
    close_segments(torch.nonzero(initialized).squeeze(-1).tolist(), final_positions)
    return {
        **{name: torch.stack(values, 0) for name, values in trajectory.items()},
        "policy_tokens": policy_tokens,
        "policy_duration_sum": duration_sum,
        "policy_duration_count": duration_count,
        "reward": reward_total,
        "latent_sample_std": latent_sample_std_total,
        "progress": progress_total,
        "invalid": invalid_total,
        "blocked": blocked_total,
        "goals": goals_total,
        "segments": segment_count,
        "tick_consistency_mse_sum": tick_consistency_mse_total,
        "segment_consistency_mse_sum": segment_consistency_mse_total,
        "tick_consistency_reward": tick_consistency_reward_total,
        "segment_consistency_reward": segment_consistency_reward_total,
        "steps": len(trajectory["actions"]) * num_agents,
        "rollout_jobs": len(multi_env.items),
    }
