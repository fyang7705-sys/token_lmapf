"""Online-dual training with decoder RL and policy imitation.

Decoder RL uses policy latents in the real environment and anchors every tick
to the frozen original tokenizer decoder. Policy IL separately collects live
controller anchors and labels short RHCR branches.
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

from .constants import apply_action
from .dynamic_models import OnlineDualToken, load_dynamic_policy, load_dynamic_tokenizer, load_online_dual
from .geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch
from .pogema_integration import _oracle_segment
from .training import seed_everything

# Parameter prefixes for decoder RL and policy IL. The shared CNN and frozen
# tokenizer twin are not updated during online-dual training.
LOW_LEVEL = (
    "gru_l.", "latent_decoder.",
)
HIGH_LEVEL = (
    "gru_h.", "latent_head.", "policy_termination_head.",
)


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
    """Train only the policy latent and termination heads."""
    for name, param in system.named_parameters():
        if name.startswith("backbone"):
            param.requires_grad_(False)
            continue
        param.requires_grad_(
            name.startswith(HIGH_LEVEL)
            and not (freeze_termination and name.startswith("policy_termination_head"))
        )


def _freeze_decoder_rl(system: torch.nn.Module, trainable: str = "decoder") -> list[torch.nn.Parameter]:
    """Freeze policy/backbone; expose decoder-side RL parameters."""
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


def _tick_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """KL(teacher || student) over every agent at one environment tick."""
    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError("decoder_rl.distillation_temperature must be positive")
    teacher_prob = torch.nn.functional.softmax(teacher_logits / temperature, dim=-1)
    student_log_prob = torch.nn.functional.log_softmax(student_logits / temperature, dim=-1)
    return torch.nn.functional.kl_div(
        student_log_prob, teacher_prob, reduction="batchmean"
    ) * (temperature ** 2)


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


def _decoder_rl_rollout_job(payload: dict) -> dict:
    """CPU worker: collect one real-environment trajectory from an epoch snapshot."""
    cfg = payload["cfg"]
    seed = int(payload["seed"])
    device = torch.device(str(payload.get("device", "cpu")))
    if device.type != "cpu":
        raise ValueError("decoder_rl.rollout_device currently supports only 'cpu'")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # The single-worker path may execute in a parent process where the
        # inter-op pool was already initialized.
        pass
    seed_everything(seed)
    system, _ = load_online_dual(str(payload["checkpoint"]), device)
    system.eval()

    from .pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
    from .pogema_data import _register_maps_once

    decoder_cfg = cfg.get("decoder_rl", {}) or {}
    online = cfg.get("online", {}) or {}
    max_token_len = int(decoder_cfg.get("max_token_len", system.tokenizer_config.max_len))
    if max_token_len > int(system.tokenizer_config.max_len):
        raise ValueError(
            f"decoder_rl.max_token_len={max_token_len} exceeds tokenizer max_len={system.tokenizer_config.max_len}"
        )
    stop_threshold = float(decoder_cfg.get("stop_threshold", 0.5))
    goal_weight = float(decoder_cfg.get("goal_completion_weight", 1.0))
    progress_weight = float(decoder_cfg.get("progress_weight", 1.0))
    invalid_penalty = float(decoder_cfg.get("invalid_static_penalty", 1.0))
    dynamic_block_penalty = float(decoder_cfg.get("dynamic_block_penalty", 0.25))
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
    h = l = None
    active_latents = torch.zeros(
        num_agents, system.tokenizer_config.cvae_latent_dim, device=device,
    )
    initialized = torch.zeros(num_agents, device=device, dtype=torch.bool)
    active_ages = torch.zeros(num_agents, device=device, dtype=torch.long)
    policy_tokens = 0
    duration_sum = 0.0
    duration_count = 0
    trajectory = {
        "frames": [], "latents": [], "actions": [], "rewards": [], "dones": [],
        "old_log_probs": [], "old_values": [], "low_inputs": [],
        "centralized_contexts": [],
    }
    reward_total = progress_total = invalid_total = blocked_total = goals_total = 0.0

    for tick in range(max_steps):
        positions = [tuple(int(v) for v in obs["global_xy"]) for obs in observations]
        goals = [tuple(int(v) for v in obs["global_target_xy"]) for obs in observations]
        frames_np = []
        for agent in range(num_agents):
            field = _cached_distance_field(distance_fields, grid, goals[agent])
            frames_np.append(_agent_frame(grid, positions, goals, agent, radius, field))
        frames = torch.from_numpy(np.asarray(frames_np, dtype=np.float32)).to(device)
        with torch.no_grad():
            spatial = system.backbone(frames)
            pooled = spatial.mean(dim=(2, 3))
            h = system.gru_h(pooled, torch.zeros_like(pooled) if h is None else h)
            policy_latents = system.latent_head(h)
            termination = system.policy_termination_head(h).squeeze(-1)
            low_input = torch.zeros_like(pooled) if l is None else l
            l = system.gru_l(pooled, low_input)

            new_token = _decoder_rl_new_token_mask(
                initialized, active_ages, termination, stop_threshold, max_token_len,
            )
            new_rows = torch.nonzero(new_token).squeeze(-1)
            if int(new_rows.numel()) > 0:
                for agent in new_rows.tolist():
                    if bool(initialized[agent]):
                        duration_sum += float(active_ages[agent])
                        duration_count += 1
                active_latents.index_copy_(
                    0, new_rows, policy_latents.index_select(0, new_rows).detach(),
                )
                initialized.index_fill_(0, new_rows, True)
                active_ages.index_fill_(0, new_rows, 0)
                policy_tokens += int(new_rows.numel())

            logits = system.decode(spatial, active_latents, l)
            distribution = torch.distributions.Categorical(logits=logits)
            actions_t = distribution.sample()
            old_log_probs = distribution.log_prob(actions_t)
            centralized_context = system.centralized_decoder_context(active_latents, l)
            old_values = system.centralized_decoder_value(
                active_latents, l, centralized_context,
            )

        next_observations, env_rewards, terminated, truncated, _ = env.step(actions_t.tolist())
        next_positions = [
            tuple(int(v) for v in obs["global_xy"]) for obs in next_observations
        ]
        progress, invalid, blocked, completed = _decoder_rl_execution_reward_terms(
            grid, distance_fields, positions, goals, actions_t, next_positions, env_rewards,
        )
        individual_reward = (
            goal_weight * completed.float()
            + progress_weight * progress
            - invalid_penalty * invalid.float()
            - dynamic_block_penalty * blocked.float()
        )
        reward = individual_reward

        trajectory["frames"].append(frames.cpu().to(torch.float16))
        trajectory["latents"].append(active_latents.cpu())
        trajectory["actions"].append(actions_t.cpu())
        trajectory["rewards"].append(reward.cpu())
        trajectory["old_log_probs"].append(old_log_probs.cpu())
        trajectory["old_values"].append(old_values.cpu())
        trajectory["low_inputs"].append(low_input.cpu())
        trajectory["centralized_contexts"].append(centralized_context.cpu())
        reward_total += float(reward.mean())
        progress_total += float(progress.mean())
        invalid_total += float(invalid.float().mean())
        blocked_total += float(blocked.float().mean())
        goals_total += float(completed.float().mean())
        observations = next_observations
        dones = torch.tensor([bool(a or b) for a, b in zip(terminated, truncated)], dtype=torch.bool)
        trajectory["dones"].append(dones)
        active_ages += 1
        h = h.detach(); l = l.detach()
        if bool(dones.all()):
            break

    duration_sum += float(active_ages[initialized].sum())
    duration_count += int(initialized.sum())
    return {
        **{name: torch.stack(values, 0) for name, values in trajectory.items()},
        "policy_tokens": policy_tokens,
        "policy_duration_sum": duration_sum,
        "policy_duration_count": duration_count,
        "reward": reward_total,
        "progress": progress_total,
        "invalid": invalid_total,
        "blocked": blocked_total,
        "goals": goals_total,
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
            "decoder_distillation_loss": 0.0,
            "decoder_reward_score": 0.0, "decoder_goal_completion_rate": 0.0,
            "decoder_dynamic_block_rate": 0.0,
        }
    trainable = _freeze_decoder_rl(system, str(decoder_cfg.get("trainable", "actor_critic")))
    if not trainable:
        return {
            "decoder_loss": 0.0, "decoder_progress_reward": 0.0,
            "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0,
            "decoder_distillation_loss": 0.0,
            "decoder_reward_score": 0.0, "decoder_goal_completion_rate": 0.0,
            "decoder_dynamic_block_rate": 0.0,
        }

    from .evaluation import _native_jobs

    online = cfg.get("online", {}) or {}
    rollout_workers = max(1, int(decoder_cfg.get("rollout_workers", 4)))
    jobs_per_epoch = int(decoder_cfg.get("rollout_jobs_per_epoch", rollout_workers))
    agent_counts = decoder_cfg.get("rollout_agent_counts", online.get("rollout_agent_counts"))
    train_scenarios = int(cfg["data"].get("train_episodes", jobs_per_epoch))
    candidate_jobs = list(_native_jobs(
        cfg, start_offset=0, count=train_scenarios, agent_counts=agent_counts,
    ))
    if not candidate_jobs:
        return {
            "decoder_loss": 0.0, "decoder_progress_reward": 0.0,
            "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0,
            "decoder_distillation_loss": 0.0,
            "decoder_reward_score": 0.0, "decoder_goal_completion_rate": 0.0,
            "decoder_dynamic_block_rate": 0.0,
        }

    optimizer = torch.optim.AdamW(trainable, lr=float(decoder_cfg.get("learning_rate", 1e-5)))
    for key in (
        "goal_completion_weight", "progress_weight",
        "invalid_static_penalty", "dynamic_block_penalty",
    ):
        if float(decoder_cfg.get(key, 0.0)) < 0:
            raise ValueError(f"decoder_rl.{key} must be non-negative")
    entropy_weight = float(decoder_cfg.get("entropy_weight", 0.0))
    distillation_weight = float(decoder_cfg.get("distillation_weight", 1.0))
    distillation_temperature = float(decoder_cfg.get("distillation_temperature", 1.0))
    if distillation_weight < 0:
        raise ValueError("decoder_rl.distillation_weight must be non-negative")
    if distillation_temperature <= 0:
        raise ValueError("decoder_rl.distillation_temperature must be positive")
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
    rollout_device = str(decoder_cfg.get("rollout_device", "cpu"))
    if torch.device(rollout_device).type != "cpu":
        raise ValueError("decoder_rl.rollout_device currently supports only 'cpu'")
    best_reward, stale = -math.inf, 0
    best_trainable_state = None
    best_metrics = None
    last = {
        "loss": 0.0, "distillation": 0.0,
        "reward": 0.0, "progress": 0.0, "invalid": 0.0,
        "blocked": 0.0, "goals": 0.0, "steps": 0.0,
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
            sampled_trainable_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in system.named_parameters()
                if parameter.requires_grad
            }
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
                    if bool(online.get("progress", True)):
                        result_iter = tqdm(
                            result_iter, total=len(payloads),
                            desc=f"decoder env rl {epoch} x{worker_count}", leave=False,
                        )
                    results = list(result_iter)

            # Freeze GAE and the teacher targets from the sampling snapshot,
            # then reuse this same rollout batch for K PPO epochs.
            system.eval()
            totals = {
                "loss": 0.0, "distillation": 0.0,
                "reward": 0.0, "progress": 0.0, "invalid": 0.0,
                "blocked": 0.0, "goals": 0.0, "steps": 0.0,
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

                frames = result["frames"].to(device=device, dtype=torch.float32)
                latents = result["latents"].to(device=device, dtype=torch.float32)
                ticks, agents = frames.shape[:2]
                with torch.no_grad():
                    flat_frames = frames.reshape(ticks * agents, *frames.shape[2:])
                    teacher_spatial_flat = twin.shared_context.backbone(flat_frames)
                    teacher_spatial = teacher_spatial_flat.view(
                        ticks, agents, *teacher_spatial_flat.shape[1:]
                    )
                    teacher_pooled = teacher_spatial.mean(dim=(3, 4))
                    teacher_low_state = torch.zeros(
                        agents, system.tokenizer_config.hidden_dim, device=device,
                    )
                    teacher_logits = []
                    for tick in range(ticks):
                        teacher_low_state = twin.low_level_gru(
                            teacher_pooled[tick], teacher_low_state,
                        )
                        teacher_logits.append(twin.latent_decoder(
                            teacher_spatial[tick], teacher_low_state, latents[tick],
                        ))
                    result["teacher_logits"] = torch.stack(teacher_logits).cpu().to(torch.float16)
                totals["reward"] += float(result["reward"])
                totals["progress"] += float(result["progress"])
                totals["invalid"] += float(result["invalid"])
                totals["blocked"] += float(result["blocked"])
                totals["goals"] += float(result["goals"])
                totals["steps"] += float(result["steps"])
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
                    "teacher_logits": torch.cat([
                        result["teacher_logits"].reshape(-1, result["teacher_logits"].shape[-1])
                        for result in nonempty
                    ]),
                }
                if int(flat["advantages"].numel()) > 1:
                    flat["advantages"] = (
                        flat["advantages"] - flat["advantages"].mean()
                    ) / (flat["advantages"].std(unbiased=False) + 1e-6)
                sample_count = int(flat["actions"].numel())
                generator = torch.Generator().manual_seed(epoch_seed + 17)
                for _ in range(ppo_epochs):
                    permutation = torch.randperm(sample_count, generator=generator)
                    for lo in range(0, sample_count, ppo_minibatch_size):
                        indices = permutation[lo : lo + ppo_minibatch_size]
                        frames_mb = flat["frames"].index_select(0, indices).to(
                            device=device, dtype=torch.float32,
                        )
                        latents_mb = flat["latents"].index_select(0, indices).to(
                            device=device, dtype=torch.float32,
                        )
                        low_inputs_mb = flat["low_inputs"].index_select(0, indices).to(
                            device=device, dtype=torch.float32,
                        )
                        with torch.no_grad():
                            spatial_mb = system.backbone(frames_mb)
                            pooled_mb = spatial_mb.mean(dim=(2, 3))
                        low_state_mb = system.gru_l(pooled_mb.detach(), low_inputs_mb.detach())
                        logits_mb = system.decode(spatial_mb, latents_mb, low_state_mb)
                        distribution = torch.distributions.Categorical(logits=logits_mb)
                        actions_mb = flat["actions"].index_select(0, indices).to(device)
                        new_log_probs = distribution.log_prob(actions_mb)
                        old_log_probs = flat["old_log_probs"].index_select(0, indices).to(device)
                        advantages_mb = flat["advantages"].index_select(0, indices).to(device)
                        actor_loss, approx_kl, clip_fraction = _ppo_clipped_policy_loss(
                            new_log_probs, old_log_probs, advantages_mb, ppo_clip_ratio,
                        )
                        centralized_context_mb = flat["centralized_contexts"].index_select(
                            0, indices,
                        ).to(device=device, dtype=torch.float32)
                        values_mb = system.centralized_decoder_value(
                            latents_mb, low_state_mb, centralized_context_mb,
                        )
                        returns_mb = flat["returns"].index_select(0, indices).to(device)
                        value_loss = torch.nn.functional.mse_loss(values_mb, returns_mb)
                        teacher_logits_mb = flat["teacher_logits"].index_select(0, indices).to(
                            device=device, dtype=torch.float32,
                        )
                        distillation_loss = _tick_distillation_loss(
                            logits_mb, teacher_logits_mb, distillation_temperature,
                        )
                        entropy = distribution.entropy().mean()
                        loss = (
                            actor_loss + value_weight * value_loss
                            - entropy_weight * entropy
                            + distillation_weight * distillation_loss
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                        optimizer.step()
                        totals["loss"] += float(loss.detach())
                        totals["distillation"] += float(distillation_loss.detach())
                        totals["approx_kl"] += float(approx_kl.detach())
                        totals["clip_fraction"] += float(clip_fraction.detach())
                        totals["actor_loss"] += float(actor_loss.detach())
                        totals["value_loss"] += float(value_loss.detach())
                        totals["entropy"] += float(entropy.detach())
                        totals["ppo_updates"] += 1
                update_count = max(int(totals["ppo_updates"]), 1)
                totals["loss"] /= update_count
                totals["distillation"] /= update_count
                totals["approx_kl"] /= update_count
                totals["clip_fraction"] /= update_count
                totals["actor_loss"] /= update_count
                totals["value_loss"] /= update_count
                totals["entropy"] /= update_count
            last = totals
            reward_monitor = totals["reward"] / max(totals["steps"], 1.0)
            print(json.dumps({
                "stage": "decoder_rl", "epoch": epoch,
                "loss": totals["loss"],
                "distillation_loss": totals["distillation"],
                "ppo_approx_kl": totals["approx_kl"],
                "ppo_clip_fraction": totals["clip_fraction"],
                "ppo_updates": totals["ppo_updates"],
                "mappo_actor_loss": totals["actor_loss"],
                "mappo_central_value_loss": totals["value_loss"],
                "mappo_entropy": totals["entropy"],
                "reward_score": reward_monitor,
                "goal_completion": totals["goals"] / max(totals["steps"], 1.0),
                "progress": totals["progress"] / max(totals["steps"], 1.0),
                "invalid_static": totals["invalid"] / max(totals["steps"], 1.0),
                "dynamic_blocked": totals["blocked"] / max(totals["steps"], 1.0),
                "policy_tokens": totals["policy_tokens"],
            }))
            if reward_monitor > best_reward + min_delta:
                best_reward, stale = reward_monitor, 0
                best_trainable_state = sampled_trainable_state
                best_metrics = dict(totals)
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
        "decoder_reward_score": last["reward"] / max(last["steps"], 1.0),
        "decoder_goal_completion_rate": last["goals"] / max(last["steps"], 1.0),
        "decoder_progress_reward": last["progress"] / max(last["steps"], 1.0),
        "decoder_invalid_static_rate": last["invalid"] / max(last["steps"], 1.0),
        "decoder_dynamic_block_rate": last["blocked"] / max(last["steps"], 1.0),
        "decoder_epochs": float(epoch),
        "decoder_distillation_loss": last["distillation"],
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


def build_expert_branch_replay(anchor: dict, horizon: int, event_min_len: int, radius: int) -> dict:
    """CPU-side RHCR replay, frame construction, action extraction, and event slicing."""
    positions = [tuple(int(v) for v in p) for p in anchor["positions"]]
    targets = [tuple(int(v) for v in t) for t in anchor["targets"]]
    streams = anchor["streams"]
    grid = np.asarray(anchor["grid"], dtype=np.uint8)
    focal = int(anchor["focal"])
    exec_frames = np.asarray(anchor["exec_frames"], dtype=np.float32)
    exec_raw_distances = np.asarray(anchor["exec_raw_distances"], dtype=np.float32)
    history_len = int(exec_frames.shape[0])
    horizon = int(horizon)
    radius = int(radius)

    pad = horizon + 6
    init_streams = [
        list(stream) + [stream[-1]] * pad if len(stream) else list(stream)
        for stream in streams
    ]
    rhcr, first_actions = _rhcr(_branch_observations(positions, targets, grid, init_streams), horizon)
    trajectories: list[list[tuple[int, int]]] = [list(positions)]
    all_actions: list[list[int]] = [first_actions]
    positions = [apply_action(p, a) for p, a in zip(positions, first_actions)]
    for i, position in enumerate(positions):
        if position == targets[i] and len(streams[i]) > 1:
            targets[i] = tuple(int(v) for v in streams[i][1])
            streams[i] = streams[i][1:]
    trajectories.append(list(positions))
    for _ in range(horizon - 1):
        actions = [int(a) for a in rhcr.act(_branch_observations(positions, targets, grid, streams))]
        all_actions.append(actions)
        positions = [apply_action(p, a) for p, a in zip(positions, actions)]
        for i, position in enumerate(positions):
            if position == targets[i] and len(streams[i]) > 1:
                targets[i] = tuple(int(v) for v in streams[i][1])
                streams[i] = streams[i][1:]
        trajectories.append(list(positions))

    field = distance_field(grid, targets[focal])
    frames = np.zeros((horizon, 3, 2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    raw_distances = np.zeros((horizon, 2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    for tick in range(horizon):
        frames[tick] = _agent_frame(grid, trajectories[tick + 1], targets, focal, radius, field)
        raw_distances[tick] = _raw_distance_patch(field, trajectories[tick + 1][focal], radius)

    focal_actions = [tick[focal] for tick in all_actions]
    focal_positions = [trajectory[focal] for trajectory in trajectories[: horizon + 1]]
    length = _oracle_segment(
        focal_actions, focal_positions, targets[focal], grid, horizon, int(event_min_len),
    )
    length = max(1, min(length, horizon))
    segments = [(0, length)]

    return {
        "frames": np.concatenate((exec_frames, frames[:length]), axis=0),
        "raw_distances": np.concatenate((exec_raw_distances, raw_distances[:length]), axis=0),
        "focal_actions": np.asarray(focal_actions[:length], dtype=np.int64),
        "segments": segments,
        "history_len": history_len,
    }


def encode_expert_branch(replay: dict, device: torch.device, twin) -> dict:
    """Encode replay segments with the frozen twin tokenizer in the main process."""
    frames_np = np.asarray(replay["frames"], dtype=np.float32)
    raw_distances_np = np.asarray(replay["raw_distances"], dtype=np.float32)
    focal_actions = np.asarray(replay["focal_actions"], dtype=np.int64)
    segments = [(int(start), int(length)) for start, length in replay["segments"]]
    history_len = int(replay["history_len"])
    with torch.no_grad():
        frames_t = torch.from_numpy(frames_np).to(device)[None]
        total_ticks = int(frames_t.shape[1])
        latents = torch.zeros(total_ticks, twin.config.cvae_latent_dim, dtype=torch.float32, device=device)
        actions = torch.zeros(total_ticks, dtype=torch.long)
        termination = torch.zeros(total_ticks)
        covered = torch.zeros(total_ticks, dtype=torch.bool)
        starts = torch.zeros(total_ticks, dtype=torch.bool)
        for seg_start, length in segments:
            length = min(int(length), int(twin.config.max_len), total_ticks - (history_len + int(seg_start)))
            if length <= 0:
                continue
            tick = history_len + seg_start
            patch = frames_t[0, tick]
            segment_actions = torch.from_numpy(
                focal_actions[seg_start : seg_start + length][None]
            ).to(device=device, dtype=torch.long)
            mean, _, _, _ = twin.encode(
                patch[:1][None],
                patch[2:][None],
                segment_actions,
                torch.tensor([length], device=device, dtype=torch.long),
                dynamic=patch[1:2][None],
                context_sequence=frames_t[:, : tick + 1],
                burn_in=tick,
            )
            latents[tick : tick + length] = mean[0]
            actions[tick : tick + length] = torch.tensor(
                focal_actions[seg_start : seg_start + length], dtype=torch.long
            )
            termination[tick + length - 1] = 1.0
            covered[tick : tick + length] = True
            starts[tick] = True

    return {
        "frames": frames_t[0],
        "raw_distances": torch.from_numpy(raw_distances_np).to(device),
        "latents": latents.cpu(), "actions": actions, "termination": termination,
        "covered": covered, "segment_starts": starts,
        "history_len": history_len,
        "n_segments": len(segments),
    }


def build_expert_branches(
    anchors: list[dict], horizon: int, event_min_len: int, radius: int,
    device: torch.device, twin, workers: int = 0, progress: bool = True,
) -> list[dict]:
    """Build expert branches; parallelize CPU RHCR replay when workers > 1."""
    workers = max(int(workers), 0)
    if workers <= 1:
        replay_iter = (
            build_expert_branch_replay(anchor, horizon, event_min_len, radius)
            for anchor in anchors
        )
        replays = list(tqdm(replay_iter, total=len(anchors), desc="branch replay", leave=False)) if progress else list(replay_iter)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            replay_iter = pool.map(
                build_expert_branch_replay,
                anchors,
                [horizon] * len(anchors),
                [event_min_len] * len(anchors),
                [radius] * len(anchors),
            )
            replays = list(tqdm(replay_iter, total=len(anchors), desc=f"branch replay x{workers}", leave=False)) if progress else list(replay_iter)
    encode_iter = (encode_expert_branch(replay, device, twin) for replay in replays)
    return list(tqdm(encode_iter, total=len(replays), desc="branch encode", leave=False)) if progress else list(encode_iter)


def _stack_branches(branches: list[dict], device: torch.device) -> dict:
    """Stack branch samples into one training batch."""
    ticks = [branch["frames"].shape[0] for branch in branches]
    max_ticks = max(ticks)
    frames = torch.zeros(len(branches), max_ticks, *branches[0]["frames"].shape[1:])
    raw_distances = torch.zeros(len(branches), max_ticks, *branches[0]["frames"].shape[2:])
    latents = torch.zeros(len(branches), max_ticks, branches[0]["latents"].shape[-1])
    actions = torch.zeros(len(branches), max_ticks, dtype=torch.long)
    termination = torch.zeros(len(branches), max_ticks)
    covered = torch.zeros(len(branches), max_ticks, dtype=torch.bool)
    starts = torch.zeros(len(branches), max_ticks, dtype=torch.bool)
    for row, branch in enumerate(branches):
        tick_count = branch["frames"].shape[0]
        frames[row, :tick_count] = branch["frames"]
        raw_distances[row, :tick_count] = branch["raw_distances"]
        latents[row, :tick_count] = branch["latents"]
        actions[row, :tick_count] = branch["actions"]
        termination[row, :tick_count] = branch["termination"]
        covered[row, :tick_count] = branch["covered"]
        starts[row, :tick_count] = branch["segment_starts"]
    return {
        "frames": frames.to(device), "latents": latents.to(device),
        "raw_distances": raw_distances.to(device),
        "actions": actions.to(device), "termination": termination.to(device),
        "covered": covered.to(device), "segment_starts": starts.to(device),
    }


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
    ))


def _policy_decision_agents(controller, num_agents: int) -> list[int]:
    return [int(agent) for agent in controller.last_policy_agents[:num_agents]]


def collect_online_anchors(
    config: dict, controller, episodes: int,
    max_anchors: int | None = None, seed_offset: int = 0,
    agent_counts: list[int] | None = None, sampling: str | None = None,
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
    steps = int(config["evaluation"]["steps"])
    train_scenarios = int(config["data"].get("train_episodes", episodes))
    candidates = list(_native_jobs(
        config, start_offset=0, count=train_scenarios, agent_counts=agent_counts,
    ))
    jobs = _sample_distinct_scenario_jobs(
        candidates, int(episodes), int(config.get("seed", 0)) + int(seed_offset),
    )
    progress = bool((config.get("online", {}) or {}).get("progress", True))
    online = config.get("online", {}) or {}
    sampling = str(sampling or online.get("anchor_sampling", "random"))
    stop_when_full = sampling in {"early_stop", "prefix"}
    anchor_budget = int(max_anchors) if stop_when_full and max_anchors is not None else None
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
                for agent in anchor_agents:
                    if anchor_budget is not None and len(anchors) >= anchor_budget:
                        break
                    anchors.append({
                        "positions": actual,
                        "targets": current_targets,
                        "streams": streams,
                        "grid": grid,
                        "focal": agent,
                        "exec_frames": np.stack(exec_histories[agent], axis=0),
                        "exec_raw_distances": np.stack(exec_raw_histories[agent], axis=0),
                    })
                if progress and hasattr(tick_iter, "set_postfix"):
                    tick_iter.set_postfix(anchors=len(anchors))
                if anchor_budget is not None and len(anchors) >= anchor_budget:
                    break
            if all(dones):
                break
        if anchor_budget is not None and len(anchors) >= anchor_budget:
            break
    if max_anchors is not None and len(anchors) > int(max_anchors):
        rng = np.random.default_rng(int(config.get("seed", 0)) + int(seed_offset))
        indices = rng.choice(len(anchors), size=int(max_anchors), replace=False)
        indices.sort()
        anchors = [anchors[int(index)] for index in indices]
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
    steps = int(config["evaluation"]["steps"])
    # Worker processes must not create their own tqdm bars: concurrent writes
    # make the console unreadable. The parent process owns the parallel
    # rollout progress bar in collect_online_anchors_parallel().
    progress = False
    online = config.get("online", {}) or {}
    stop_when_full = str(sampling) in {"early_stop", "prefix"}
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
        inference_threads=int(online.get("rollout_inference_threads", 1)),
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
            for agent in anchor_agents:
                if stop_when_full and max_anchors is not None and len(anchors) >= int(max_anchors):
                    break
                anchors.append({
                    "positions": actual,
                    "targets": current_targets,
                    "streams": streams,
                    "grid": grid,
                    "focal": agent,
                    "exec_frames": np.stack(exec_histories[agent], axis=0),
                    "exec_raw_distances": np.stack(exec_raw_histories[agent], axis=0),
                })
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
) -> list[dict]:
    """Parallel rollout over independent benchmark jobs."""
    from .evaluation import _native_jobs

    train_scenarios = int(config["data"].get("train_episodes", episodes))
    candidates = list(_native_jobs(
        config, start_offset=0, count=train_scenarios, agent_counts=agent_counts,
    ))
    if not candidates:
        return []
    jobs = _sample_distinct_scenario_jobs(
        candidates, int(episodes), int(config.get("seed", 0)) + int(seed_offset),
    )
    workers = max(1, min(int(workers), len(jobs)))
    sampling = str(sampling or (config.get("online", {}) or {}).get("anchor_sampling", "random"))
    stop_when_full = sampling in {"early_stop", "prefix"}
    per_job_budget = max(1, math.ceil(int(max_anchors) / len(jobs))) if stop_when_full else None
    rollout_device = torch.device(str(
        (config.get("online", {}) or {}).get("rollout_device", "cpu")
    ))
    if rollout_device.type != "cpu":
        raise ValueError("online.rollout_device currently supports only 'cpu' for parallel policy IL")
    args = [
        (
            config, str(Path(system_path).resolve()), str(rollout_device), job_index, len(jobs), job,
            seed_offset, per_job_budget, sampling,
        )
        for job_index, job in enumerate(jobs)
    ]
    progress = bool((config.get("online", {}) or {}).get("progress", True))
    anchors: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result_iter = pool.map(_collect_online_anchor_job, args)
        if progress:
            result_iter = tqdm(result_iter, total=len(args), desc=f"online rollout jobs x{workers}", leave=False)
        for job_anchors in result_iter:
            anchors.extend(job_anchors)
    if len(anchors) > int(max_anchors):
        rng = np.random.default_rng(int(config.get("seed", 0)) + int(seed_offset))
        indices = rng.choice(len(anchors), size=int(max_anchors), replace=False)
        indices.sort()
        anchors = [anchors[int(index)] for index in indices]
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
    online = cfg.get("online", {}) or {}
    iterations = int(online.get("iterations", 8))
    resume_from = int(online.get("resume_from", 0))
    probe_every = int(online.get("probe_every", 1))
    models_dir = run_dir / "models"
    metrics_dir = run_dir / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / f"online_dual_{method}.pt"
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
        _save_system(*load_online_dual(str(checkpoint_path.resolve()), device), models_dir / f"online_dual_{method}_iter{iteration:02d}.pt")
        print(json.dumps({
            "stage": "train_online_dual", "iteration": iteration,
            "decoder_loss": row.get("decoder_loss", 0.0),
            "decoder_reward_score": row.get("decoder_reward_score", 0.0),
            "decoder_goal_completion": row.get("decoder_goal_completion_rate", 0.0),
            "decoder_progress": row.get("decoder_progress_reward", 0.0),
            "decoder_invalid_static": row.get("decoder_invalid_static_rate", 0.0),
            "decoder_dynamic_blocked": row.get("decoder_dynamic_block_rate", 0.0),
            "decoder_distillation_loss": row.get("decoder_distillation_loss", 0.0),
            "policy_loss": row.get("policy_high_loss", 0.0),
            "policy_termination_loss": row.get("policy_termination_loss", 0.0),
            "throughput": row.get("probe_avg_throughput", None),
            "static_rejections": row.get("probe_token_static_rejections", None),
            "reservation_rejections": row.get("probe_token_reservation_rejections", None),
        }))
    result = {
        "method": method, "architecture": "online_dual",
        "frozen": "backbone,tokenizer encoder",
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
    checkpoint_path = models_dir / f"online_dual_{method}.pt"

    system_path = Path(system_path)
    if checkpoint_path.exists():
        system, twin = load_online_dual(str(checkpoint_path.resolve()), device)
    elif system_path.exists():
        system, twin = load_online_dual(str(system_path.resolve()), device)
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
    result = {
        "method": method,
        "architecture": "online_dual",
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
    online = cfg.get("online", {}) or {}
    rollout_workers = int(online.get("rollout_workers", 1))
    rollout_episodes = int(online.get(
        "rollout_jobs_per_iteration", online.get("rollout_episodes", rollout_workers),
    ))
    anchors_per_iteration = int(online.get("anchors_per_iteration", 64))
    branch_horizon = int(online.get("branch_horizon", 24))
    high_epochs = int(online.get("high_epochs", 1))
    policy_max_epochs = int(online.get("policy_max_epochs", max(high_epochs, 1)))
    policy_min_epochs = int(online.get("policy_min_epochs", 1))
    policy_patience = int(online.get("policy_patience", 2))
    policy_min_delta = float(online.get("policy_min_delta", 1e-4))
    batch_size = int(online.get("batch_size", 16))
    branch_workers = int(online.get("branch_workers", 0))
    anchor_sampling = str(online.get("anchor_sampling", "random"))
    high_learning_rate = float(online.get("high_learning_rate", online.get("learning_rate", 3e-4)))
    action_loss_weight = float(online.get("action_loss_weight", 1.0))
    termination_weight = float(online.get("termination_weight", 1.0))
    freeze_termination = bool(online.get("freeze_termination", False))
    event_min_len = int(data_cfg.get("event_min_len", 3))
    radius = int(data_cfg.get("patch_radius", 5))

    models_dir = run_dir / "models"
    metrics_dir = run_dir / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / f"online_dual_{method}.pt"

    system_path = Path(system_path)
    if checkpoint_path.exists():
        system, twin = load_online_dual(str(checkpoint_path.resolve()), device)
    elif system_path.exists():
        system, twin = load_online_dual(str(system_path.resolve()), device)
    else:
        twin = load_dynamic_tokenizer(str(Path(tokenizer_path).resolve()), device)
        policy = load_dynamic_policy(str(Path(policy_path).resolve()), device)
        system = OnlineDualToken(twin, policy).to(device).eval()
        system_path.parent.mkdir(parents=True, exist_ok=True)
        _save_system(system, twin, system_path)
    _save_system(system, twin, checkpoint_path)
    controller = _make_controller(cfg, checkpoint_path, device)

    if rollout_workers > 1:
        anchors = collect_online_anchors_parallel(
            cfg, checkpoint_path, device, rollout_episodes,
            max_anchors=anchors_per_iteration, seed_offset=seed,
            agent_counts=cfg.get("online", {}).get("rollout_agent_counts"),
            workers=rollout_workers, sampling=anchor_sampling,
        )
    else:
        anchors = collect_online_anchors(
            cfg, controller, rollout_episodes,
            max_anchors=anchors_per_iteration, seed_offset=seed,
            agent_counts=cfg.get("online", {}).get("rollout_agent_counts"),
            sampling=anchor_sampling,
        )
    if not anchors:
        raise RuntimeError("no anchors collected for policy IL")
    branches = build_expert_branches(
        anchors, branch_horizon, event_min_len, radius, device, twin,
        workers=branch_workers, progress=bool(online.get("progress", True)),
    )

    system.train()
    _freeze_policy_il(system, freeze_termination)
    trainable = [p for p in system.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=high_learning_rate)
    last_metrics = {"high_loss": 0.0, "action_loss": 0.0, "termination_loss": 0.0, "high_accuracy": 0.0, "epochs": 0.0}
    best_loss, stale = math.inf, 0
    max_epochs = max(high_epochs, policy_max_epochs)
    for epoch in range(1, max_epochs + 1):
        totals = {"high_loss": 0.0, "action_loss": 0.0, "termination_loss": 0.0, "high_accuracy": 0.0}
        steps = 0
        indices = torch.randperm(len(branches))
        for lo in range(0, len(branches), batch_size):
            mini = _stack_branches([branches[index] for index in indices[lo : lo + batch_size]], device)
            optimizer.zero_grad(set_to_none=True)
            out = system.unroll(
                mini["frames"], mini["latents"], mini["actions"],
                mini["termination"], mini["covered"], mini["segment_starts"],
                action_loss_weight=action_loss_weight,
                termination_weight=termination_weight,
                decode_latents="labels",
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimizer.step()
            for name in totals:
                totals[name] += float(out[name].detach())
            steps += 1
        last_metrics = {name: value / max(steps, 1) for name, value in totals.items()}
        last_metrics["epochs"] = float(epoch)
        print(json.dumps({
            "stage": "policy_il", "epoch": epoch,
            "high_loss": last_metrics["high_loss"],
            "termination_loss": last_metrics["termination_loss"],
            "high_accuracy": last_metrics["high_accuracy"],
        }))
        if last_metrics["high_loss"] < best_loss - policy_min_delta:
            best_loss, stale = last_metrics["high_loss"], 0
        else:
            stale += 1
        if epoch >= max(policy_min_epochs, high_epochs) and policy_patience > 0 and stale >= policy_patience:
            break

    system.to(device).eval()
    _save_system(system, twin, checkpoint_path)
    result = {
        "method": method,
        "architecture": "online_dual",
        "n_anchors": len(anchors),
        "n_segments": sum(branch["n_segments"] for branch in branches),
        **last_metrics,
    }
    (metrics_dir / f"policy_il_{method}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint_path, result
