"""Online-dual decoder RL in the real environment."""

from __future__ import annotations

import json
import math
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from ...core.constants import WAIT, action_from_positions, apply_action
from ...models.dynamic_models import (
    load_online_dual,
)
from ..share.ppo import PPOTrainerBase
from ..share.multi_env import (
    RolloutMultiEnv, group_jobs, sample_categorical_by_env,
)
from ..share.runtime import (
    _cached_distance_field,
    _configure_rollout_worker,
    _decoder_rl_agent_frames_vectorized,
    _decoder_rl_reservation_pibt_actions,
    _rollout_map_key,
    _sample_distinct_scenario_jobs,
    load_rollout_distance_fields,
    preprocess_rollout_distance_fields,
)
from ...training.training import seed_everything

# Decoder RL trains only the low-level execution branch and its critic.
LOW_LEVEL = (
    "decoder_backbone.", "gru_l.", "latent_decoder.",
)
HIGH_LEVEL = (
    "policy_backbone.", "gru_h.", "policy_planner.",
    "latent_head.",
    "policy_termination_head.",
)


def _decoder_checkpoint_path(models_dir: Path, method: str) -> Path:
    """Checkpoint namespace for decoder RL."""
    return models_dir / f"online_dual_decoder_rl_{method}.pt"


def _save_system(system, twin, path: Path) -> None:
    """Persist the system checkpoint plus the frozen twin's weights.

    load_online_dual rebuilds the twin from the embedded config alone; its
    weights would be random unless the checkpoint
    carries them explicitly.
    """
    ckpt = system.checkpoint()
    ckpt["twin_state_dict"] = twin.state_dict()
    torch.save(ckpt, path)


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


def _ppo_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    old_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return PPOTrainerBase.tick_gae(rewards, dones, old_values, gamma, gae_lambda)


def _ppo_clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return PPOTrainerBase.clipped_policy_loss(
        new_log_probs, old_log_probs, advantages, clip_ratio,
    )


def _decoder_rl_rollout_job(payload: dict) -> dict:
    """CPU worker: collect one real-environment trajectory from an epoch snapshot."""
    cfg = payload["cfg"]
    seeds = [int(seed) for seed in payload["seeds"]]
    device = torch.device(str(payload.get("device", "cpu")))
    _configure_rollout_worker(seeds[0])
    system, twin = load_online_dual(str(payload["checkpoint"]), device)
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
        trajectory["latents"].append(active_latents.cpu())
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


def _decoder_rollout_payloads(
    cfg: dict,
    checkpoint: Path,
    jobs: list[tuple],
    seed: int,
    device: str,
    distance_cache: dict[str, Path],
) -> list[dict]:
    radius = int(cfg["data"].get("patch_radius", 5))
    groups = group_jobs(
        jobs, int(cfg["decoder_rl"]["rollout_envs_per_worker"]),
    )
    payloads = []
    offset = 0
    for group in groups:
        payloads.append({
            "cfg": cfg,
            "checkpoint": str(checkpoint),
            "jobs": group,
            "seeds": [int(seed) + offset + index for index in range(len(group))],
            "device": device,
            "distance_fields": [
                str(distance_cache[_rollout_map_key(job, radius)])
                for job in group
            ],
        })
        offset += len(group)
    return payloads


def _collect_decoder_payloads(
    payloads: list[dict], pool: ProcessPoolExecutor | None,
    description: str, show_progress: bool,
) -> list[dict]:
    if pool is None:
        results = map(_decoder_rl_rollout_job, payloads)
    else:
        results = pool.map(_decoder_rl_rollout_job, payloads)
    collected = []
    progress = tqdm(
        total=sum(len(payload["jobs"]) for payload in payloads),
        desc=description, unit="job", disable=not show_progress,
        leave=True, dynamic_ncols=True,
    )
    for result in results:
        collected.append(result)
        progress.update(int(result["rollout_jobs"]))
    progress.close()
    return collected


def _environment_decoder_rl_update(
    system,
    twin,
    cfg: dict,
    device: torch.device,
    seed_offset: int,
    distance_cache_root: Path,
) -> dict[str, float]:
    decoder_cfg = cfg.get("decoder_rl", {}) or {}
    if not bool(decoder_cfg.get("enabled", False)):
        return {
            "decoder_loss": 0.0, "decoder_progress_reward": 0.0,
            "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0,
            "decoder_reward_score": 0.0, "decoder_goal_completion_rate": 0.0,
            "decoder_dynamic_block_rate": 0.0,
            "decoder_tick_progress_reward": 0.0,
            "decoder_latent_consistency_mse": 0.0, "decoder_segments": 0,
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
            "decoder_latent_consistency_mse": 0.0, "decoder_segments": 0,
        }

    from ...pogema.evaluation import _native_jobs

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
            "decoder_latent_consistency_mse": 0.0, "decoder_segments": 0,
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
    distance_cache = preprocess_rollout_distance_fields(
        [*candidate_jobs, *validation_jobs_fixed],
        distance_cache_root, int(cfg["data"].get("patch_radius", 5)),
    )
    best_reward, stale = -math.inf, 0
    best_trainable_state = None
    best_metrics = None
    last = {
        "loss": 0.0, "reward": 0.0, "segment_reward": 0.0,
        "tick_progress_reward": 0.0, "progress": 0.0, "invalid": 0.0,
        "blocked": 0.0, "goals": 0.0, "steps": 0.0,
        "segments": 0, "latent_consistency_sum": 0.0,
        "approx_kl": 0.0, "clip_fraction": 0.0, "ppo_updates": 0,
        "actor_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
        "policy_tokens": 0, "policy_duration_sum": 0.0, "policy_duration_count": 0,
    }
    envs_per_worker = int(decoder_cfg["rollout_envs_per_worker"])
    worker_tasks = max(
        math.ceil(jobs_per_epoch / envs_per_worker),
        math.ceil(validation_jobs_count / envs_per_worker),
    )
    worker_count = min(rollout_workers, worker_tasks)
    pool_context = (
        ProcessPoolExecutor(max_workers=worker_count)
        if worker_count > 1 else nullcontext(None)
    )
    with tempfile.TemporaryDirectory(prefix="token_lmapf_decoder_rl_") as temp_dir, pool_context as pool:
        snapshot_path = Path(temp_dir) / "sampling.pt"
        for epoch in range(1, max_epochs + 1):
            epoch_seed = int(seed_offset) + epoch * 100_000
            jobs = _sample_distinct_scenario_jobs(candidate_jobs, jobs_per_epoch, epoch_seed)
            system.to(device).eval()
            _save_system(system, twin, snapshot_path)
            payloads = _decoder_rollout_payloads(
                cfg, snapshot_path, jobs, epoch_seed,
                rollout_device, distance_cache,
            )
            results = _collect_decoder_payloads(
                payloads, pool, f"decoder env rl {epoch}",
                bool(decoder_cfg.get("progress", True)),
            )

            # Freeze GAE from the sampling snapshot, then reuse this same
            # rollout batch for K PPO epochs.
            system.eval()
            totals = {
                "loss": 0.0, "reward": 0.0, "segment_reward": 0.0,
                "tick_progress_reward": 0.0, "progress": 0.0, "invalid": 0.0,
                "blocked": 0.0, "goals": 0.0, "steps": 0.0,
                "segments": 0, "latent_consistency_sum": 0.0,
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
                totals["latent_consistency_sum"] += float(result["latent_consistency_sum"])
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
                flat["advantages"] = PPOTrainerBase.normalize_advantages(
                    flat["advantages"]
                )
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
                        decoder_spatial_mb = system.decoder_backbone(frames_mb)
                        decoder_pooled_mb = decoder_spatial_mb.mean(dim=(2, 3))
                        low_state_mb = system.gru_l(
                            decoder_pooled_mb, low_inputs_mb.detach(),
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
            validation_payloads = _decoder_rollout_payloads(
                cfg, validation_snapshot_path, validation_jobs_fixed,
                validation_seed, rollout_device, distance_cache,
            )
            validation_results = _collect_decoder_payloads(
                validation_payloads, pool, f"decoder val {epoch}",
                bool(decoder_cfg.get("progress", True)),
            )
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
                "latent_consistency_mse": totals["latent_consistency_sum"] / segment_denominator,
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
        "decoder_latent_consistency_mse": (
            last["latent_consistency_sum"] / max(last["segments"], 1)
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


def run_decoder_rl_stage(
    source_path: Path, output_path: Path, run_dir: Path,
    cfg: dict, device: torch.device, seed: int,
) -> tuple[Path, dict]:
    """Run only the real-environment decoder actor-critic stage."""
    seed_everything(seed + 5)

    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    system, twin = load_online_dual(str(source_path), device)
    metrics = _environment_decoder_rl_update(
        system, twin, cfg, device, seed, run_dir / "cache" / "distance_fields",
    )
    system.to(device).eval()
    _save_system(system, twin, output_path)
    result = {
        "architecture": "deterministic_spatial_online_dual",
        **metrics,
    }
    (metrics_dir / "decoder_rl.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path, result
