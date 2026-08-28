from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ...core.constants import WAIT, action_from_positions, apply_action
from ...models.policy_models import load_policy_rl_checkpoint
from ..share.multi_env import RolloutMultiEnv, sample_categorical_by_env
from ..share.runtime import (
    _cached_distance_field,
    _configure_rollout_worker,
    _decoder_rl_agent_frames_vectorized,
    _decoder_rl_reservation_pibt_actions,
    load_rollout_distance_fields,
)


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
    """Return per-dimension MSE between realized and issued latents."""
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
        realized_latent = twin.intent_encoder(
            contexts, spatial, actions, lengths,
        )
    return (realized_latent - issued_latents).square().mean(-1)


def _decoder_rl_segment_reward(
    goal_completions: torch.Tensor,
    progress_delta: torch.Tensor,
    invalid_static: torch.Tensor,
    dynamic_blocked: torch.Tensor,
    latent_consistency: torch.Tensor,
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
        - float(latent_consistency_weight) * latent_consistency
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
    segment_reward_total = 0.0
    latent_consistency_total = 0.0
    segment_contexts = torch.zeros(
        num_agents, system.tokenizer_config.hidden_dim, device=device,
    )
    segment_spatial = torch.zeros(
        num_agents, system.tokenizer_config.hidden_dim, 3, 3, device=device,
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
        "frames": [], "latents": [],
        "actions": [], "rewards": [], "dones": [],
        "old_log_probs": [], "old_values": [], "low_inputs": [],
        "centralized_contexts": [],
    }
    reward_total = tick_progress_total = 0.0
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
        nonlocal segment_reward_total, latent_consistency_total, reward_total
        nonlocal progress_total, invalid_total, blocked_total, goals_total
        if not rows:
            return
        if not trajectory["rewards"]:
            raise RuntimeError("cannot close a decoder token before its first action")
        chunks = [segment_actions[agent] for agent in rows]
        latent_consistency = _decoder_rl_latent_reencoding_mse(
            twin,
            segment_contexts.index_select(0, torch.tensor(rows, device=device)),
            segment_spatial.index_select(0, torch.tensor(rows, device=device)),
            chunks,
            active_policy_latents.index_select(0, torch.tensor(rows, device=device)),
        )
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
        progress_t = torch.tensor(completed_progress, device=device)
        goals_t = torch.tensor([segment_goal_completions[a] for a in rows], device=device)
        invalid_t = torch.tensor([segment_invalid[a] for a in rows], device=device)
        blocked_t = torch.tensor([segment_blocked[a] for a in rows], device=device)
        terminal_reward = _decoder_rl_segment_reward(
            goals_t, progress_t, invalid_t, blocked_t, latent_consistency,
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
        latent_consistency_total += float(latent_consistency.sum())
        reward_total += float(terminal_reward.sum())
        progress_total += float(progress_t.sum())
        invalid_total += float(invalid_t.sum())
        blocked_total += float(blocked_t.sum())
        goals_total += float(goals_t.sum())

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
                issued_latents = system.issue_latent(
                    h, policy_spatial, new_rows,
                ).detach()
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
        # PPO stores the sampled proposal and its log-probability. The safety
        # executor only changes the environment transition; segment
        # re-encoding below still uses the realized position delta.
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
        progress_rows = []
        invalid_rows = []
        blocked_rows = []
        completed_rows = []
        for env_index, item in enumerate(multi_env.items):
            sl = item.agent_slice
            row = _decoder_rl_execution_reward_terms(
                item.grid, distance_fields[env_index],
                positions_by_env[env_index], goals_by_env[env_index],
                actions_t[sl], next_positions_by_env[env_index],
                rewards_by_env[env_index],
            )
            progress_rows.append(row[0])
            invalid_rows.append(row[1])
            blocked_rows.append(row[2])
            completed_rows.append(row[3])
        progress = torch.cat(progress_rows)
        invalid = torch.cat(invalid_rows)
        blocked = torch.cat(blocked_rows)
        completed = torch.cat(completed_rows)
        reward = _decoder_rl_tick_progress_reward(progress, tick_progress_weight)
        for agent in range(num_agents):
            segment_actions[agent].append(
                action_from_positions(positions[agent], next_positions[agent])
            )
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
        tick_progress_total += tick_reward_sum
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
        "segment_reward": segment_reward_total,
        "tick_progress_reward": tick_progress_total,
        "progress": progress_total,
        "invalid": invalid_total,
        "blocked": blocked_total,
        "goals": goals_total,
        "segments": segment_count,
        "latent_consistency_sum": latent_consistency_total,
        "steps": len(trajectory["actions"]) * len(multi_env.items),
        "rollout_jobs": len(multi_env.items),
    }
