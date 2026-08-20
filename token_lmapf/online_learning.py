"""Online-dual training with decoder RL and policy imitation.

Each iteration collects live controller anchors, labels short RHCR branches,
runs decoder actor-critic in the real environment, then trains policy IL on
the branch labels.
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .constants import NUM_ACTIONS, apply_action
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
        "critic": ("decoder_value_head.",),
        "decoder": LOW_LEVEL + ("decoder_value_head.",),
        "low": LOW_LEVEL + ("decoder_value_head.",),
        "gru_l_decoder": LOW_LEVEL + ("decoder_value_head.",),
        "actor_critic": LOW_LEVEL + ("decoder_value_head.",),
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


def _decoder_rl_reward_terms(
    batch: dict,
    rows: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    frames = batch["frames"]
    flat_frames = frames.reshape(frames.shape[0] * frames.shape[1], *frames.shape[2:])
    distance_source = batch["raw_distances"]
    distance = distance_source.reshape(
        distance_source.shape[0] * distance_source.shape[1], *distance_source.shape[2:]
    ).index_select(0, rows)
    center = distance.shape[-1] // 2
    before = distance[:, center, center]
    coords = torch.tensor(
        [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
        device=distance.device, dtype=torch.long,
    ).index_select(0, actions.clamp(0, NUM_ACTIONS - 1))
    xs = center + coords[:, 0]
    ys = center + coords[:, 1]
    inside = (xs >= 0) & (xs < distance.shape[-2]) & (ys >= 0) & (ys < distance.shape[-1])
    after = torch.zeros_like(before)
    valid_rows = torch.nonzero(inside).squeeze(-1)
    if int(valid_rows.numel()) > 0:
        after[valid_rows] = distance[valid_rows, xs[valid_rows], ys[valid_rows]]
    invalid = ~inside
    patch = flat_frames.index_select(0, rows)[:, 0]
    if int(valid_rows.numel()) > 0:
        invalid_static = patch[valid_rows, xs[valid_rows], ys[valid_rows]] > 0.5
        invalid[valid_rows] |= invalid_static
    limit = float(np.iinfo(np.int32).max)
    reachable = (before < limit) & (after < limit)
    progress = torch.where(invalid | ~reachable, torch.zeros_like(before), before - after)
    return progress, invalid


def _select_rl_latents(
    policy_latents: torch.Tensor,
    expert_latents: torch.Tensor | None,
    mode: str,
    perturb_std: float = 0.05,
) -> torch.Tensor:
    zero = torch.zeros_like(policy_latents)
    random = torch.randn_like(policy_latents)
    if mode == "policy":
        return policy_latents
    if mode == "expert":
        return expert_latents if expert_latents is not None else policy_latents
    if mode == "zero":
        return zero
    if mode == "random":
        return random
    if mode == "robust":
        posterior = expert_latents if expert_latents is not None else policy_latents
        perturbed = posterior + float(perturb_std) * torch.randn_like(posterior)
        draw = torch.rand(policy_latents.shape[0], device=policy_latents.device)
        return torch.where(draw[:, None] < 0.5, posterior, torch.where(
            draw[:, None] < 0.8, policy_latents, perturbed,
        ))
    raise ValueError(f"unsupported decoder_rl.latent_mix={mode!r}")


def _environment_decoder_rl_update(
    system,
    twin,
    branches: list[dict],
    cfg: dict,
    device: torch.device,
    seed_offset: int,
) -> dict[str, float]:
    decoder_cfg = cfg.get("decoder_rl", {}) or {}
    if not bool(decoder_cfg.get("enabled", False)):
        return {"decoder_loss": 0.0, "decoder_progress_reward": 0.0, "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0}
    trainable = _freeze_decoder_rl(system, str(decoder_cfg.get("trainable", "actor_critic")))
    if not trainable:
        return {"decoder_loss": 0.0, "decoder_progress_reward": 0.0, "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0}

    from .evaluation import _native_jobs
    from .pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
    from .pogema_data import _register_maps_once

    online = cfg.get("online", {}) or {}
    benchmark_root = Path(cfg["pogema"]["benchmark_root"])
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    episodes = int(decoder_cfg.get("rollout_episodes", online.get("rollout_episodes", 1)))
    max_steps = int(decoder_cfg.get("rollout_steps", cfg["evaluation"]["steps"]))
    agent_counts = decoder_cfg.get("rollout_agent_counts", online.get("rollout_agent_counts"))
    jobs = list(_native_jobs(cfg, start_offset=0, count=episodes, agent_counts=agent_counts))
    if not jobs:
        return {"decoder_loss": 0.0, "decoder_progress_reward": 0.0, "decoder_invalid_static_rate": 0.0, "decoder_epochs": 0.0}

    optimizer = torch.optim.AdamW(trainable, lr=float(decoder_cfg.get("learning_rate", 1e-5)))
    progress_weight = float(decoder_cfg.get("progress_weight", 1.0))
    invalid_penalty = float(decoder_cfg.get("invalid_static_penalty", 1.0))
    entropy_weight = float(decoder_cfg.get("entropy_weight", 0.0))
    latent_mix = str(decoder_cfg.get("latent_mix", "robust"))
    perturb_std = float(decoder_cfg.get("posterior_perturb_std", 0.05))
    posterior_bank = None
    if branches:
        posterior_chunks = []
        for branch in branches:
            starts = torch.nonzero(branch["segment_starts"].bool()).squeeze(-1)
            if int(starts.numel()) > 0:
                posterior_chunks.append(branch["latents"].index_select(0, starts).float())
        if posterior_chunks:
            posterior_bank = torch.cat(posterior_chunks, 0).to(device)
    max_epochs = int(decoder_cfg.get("max_epochs", decoder_cfg.get("epochs", 8)))
    min_epochs = int(decoder_cfg.get("min_epochs", 1))
    patience = int(decoder_cfg.get("patience", 2))
    min_delta = float(decoder_cfg.get("min_delta", 1e-4))
    radius = int(cfg["data"].get("patch_radius", 5))
    gamma = float(decoder_cfg.get("gamma", 0.97))
    gae_lambda = float(decoder_cfg.get("gae_lambda", 0.95))
    value_weight = float(decoder_cfg.get("value_weight", 0.5))
    max_grad_norm = float(decoder_cfg.get("max_grad_norm", 1.0))
    max_token_len = int(decoder_cfg.get("max_token_len", 10))
    stop_threshold = float(decoder_cfg.get("stop_threshold", 0.5))
    best_reward, stale = -math.inf, 0
    last = {"loss": 0.0, "progress": 0.0, "invalid": 0.0, "steps": 0.0}
    for epoch in range(1, max_epochs + 1):
        system.train()
        system.backbone.eval()
        system.gru_h.eval()
        system.latent_head.eval()
        system.policy_termination_head.eval()
        totals = {"loss": 0.0, "progress": 0.0, "invalid": 0.0, "steps": 0.0}
        job_iter = tqdm(jobs, desc=f"decoder env rl {epoch}", leave=False) if bool(online.get("progress", True)) else jobs
        for _, maps, _, scenario, num_agents in job_iter:
            _register_maps_once(registry, maps)
            starts = scenario["agents_xy"][:num_agents]
            streams = scenario["targets_xy"][:num_agents]
            targets = [stream[0] for stream in streams]
            env = wrap_global_guidance(create_env_base(Environment(
                name="Environment", size=_map_size(maps[scenario["map_name"]]),
                map_name=scenario["map_name"], agents_xy=starts, targets_xy=targets,
                possible_targets_xy=sorted({tuple(p) for stream in streams for p in stream}),
                num_agents=num_agents, max_episode_steps=max_steps, obs_radius=radius,
                observation_type="POMAPF", collision_system="soft", on_target="restart",
                seed=int(scenario.get("seed", cfg["seed"])) + int(seed_offset) + epoch,
                with_animation=False,
            )))
            observations, _ = env.reset()
            h = l = None
            active_latents = None
            active_age = None
            rewards = dones = info = None
            rollout = []
            for _step in range(max_steps):
                grid = np.asarray(observations[0]["global_obstacles"], dtype=np.uint8)
                positions = [tuple(int(v) for v in obs["global_xy"]) for obs in observations]
                goals = [tuple(int(v) for v in obs["global_target_xy"]) for obs in observations]
                frames_np, raw_np = [], []
                for agent in range(num_agents):
                    field = distance_field(grid, goals[agent])
                    frames_np.append(_agent_frame(grid, positions, goals, agent, radius, field))
                    raw_np.append(_raw_distance_patch(field, positions[agent], radius))
                frames = torch.from_numpy(np.asarray(frames_np, dtype=np.float32)).to(device)
                raw_distances = torch.from_numpy(np.asarray(raw_np, dtype=np.float32)).to(device)
                with torch.no_grad():
                    spatial = system.backbone(frames)
                    pooled = spatial.mean(dim=(2, 3))
                    if h is None:
                        h = torch.zeros_like(pooled)
                    h = system.gru_h(pooled, h.detach())
                    latent = system.latent_head(h)
                    termination_logit = system.policy_termination_head(h).squeeze(-1)
                    if l is None:
                        l = torch.zeros_like(pooled)
                l = system.gru_l(pooled.detach(), l.detach())
                if active_latents is None:
                    active_latents = torch.zeros_like(latent)
                    active_age = torch.full((num_agents,), max_token_len, device=device, dtype=torch.long)
                assert active_age is not None
                ended_by_stop = torch.sigmoid(termination_logit.detach()) > stop_threshold
                new_token = (active_age >= max_token_len) | ended_by_stop
                if bool(new_token.any()):
                    expert_latents = None
                    if posterior_bank is not None and latent_mix in {"expert", "robust"}:
                        bank_rows = torch.randint(posterior_bank.shape[0], (num_agents,), device=device)
                        expert_latents = posterior_bank.index_select(0, bank_rows)
                    fresh_latents = _select_rl_latents(latent.detach(), expert_latents, latent_mix, perturb_std)
                    active_latents = torch.where(new_token[:, None], fresh_latents, active_latents)
                    active_age = torch.where(new_token, torch.zeros_like(active_age), active_age)
                decode_latents = active_latents
                logits = system.decode(spatial, decode_latents, l)
                values = system.decoder_value(decode_latents, l)
                distribution = torch.distributions.Categorical(logits=logits)
                actions_t = distribution.sample()
                log_prob = distribution.log_prob(actions_t)
                entropy = distribution.entropy()
                batch = {"frames": frames[:, None], "raw_distances": raw_distances[:, None]}
                rows = torch.arange(num_agents, device=device)
                progress, invalid = _decoder_rl_reward_terms(batch, rows, actions_t)
                reward = progress_weight * progress - invalid_penalty * invalid.float()
                rollout.append({
                    "log_prob": log_prob,
                    "entropy": entropy,
                    "value": values,
                    "reward": reward.detach(),
                    "done": torch.zeros_like(reward, dtype=torch.bool),
                })
                totals["progress"] += float(progress.mean().detach())
                totals["invalid"] += float(invalid.float().mean().detach())
                totals["steps"] += 1.0
                observations, rewards, terminated, truncated, info = env.step(actions_t.detach().cpu().tolist())
                dones = [bool(a or b) for a, b in zip(terminated, truncated)]
                rollout[-1]["done"] = torch.tensor(dones, device=device, dtype=torch.bool)
                active_age = active_age + 1
                if all(dones):
                    break
                h = h.detach(); l = l.detach()
            if rollout:
                with torch.no_grad():
                    next_value = torch.zeros_like(rollout[-1]["value"])
                    advantage = torch.zeros_like(next_value)
                    returns = []
                    advantages = []
                    for step in reversed(rollout):
                        not_done = (~step["done"]).float()
                        delta = step["reward"] + gamma * next_value * not_done - step["value"].detach()
                        advantage = delta + gamma * gae_lambda * not_done * advantage
                        advantages.append(advantage)
                        returns.append(advantage + step["value"].detach())
                        next_value = step["value"].detach()
                    advantages.reverse(); returns.reverse()
                log_probs = torch.cat([step["log_prob"] for step in rollout])
                entropies = torch.cat([step["entropy"] for step in rollout])
                values = torch.cat([step["value"] for step in rollout])
                advantages_t = torch.cat(advantages)
                returns_t = torch.cat(returns)
                if int(advantages_t.numel()) > 1:
                    advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std(unbiased=False) + 1e-6)
                actor_loss = -(log_probs * advantages_t.detach()).mean()
                value_loss = torch.nn.functional.mse_loss(values, returns_t)
                loss = actor_loss + value_weight * value_loss - entropy_weight * entropies.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                totals["loss"] += float(loss.detach())
        last = totals
        reward_monitor = totals["progress"] / max(totals["steps"], 1.0) - invalid_penalty * totals["invalid"] / max(totals["steps"], 1.0)
        print(json.dumps({
            "stage": "decoder_rl", "epoch": epoch,
            "loss": totals["loss"] / max(len(jobs), 1),
            "progress": totals["progress"] / max(totals["steps"], 1.0),
            "invalid_static": totals["invalid"] / max(totals["steps"], 1.0),
        }))
        if reward_monitor > best_reward + min_delta:
            best_reward, stale = reward_monitor, 0
        else:
            stale += 1
        if epoch >= min_epochs and patience > 0 and stale >= patience:
            break
    return {
        "decoder_loss": last["loss"] / max(last["steps"], 1.0),
        "decoder_progress_reward": last["progress"] / max(last["steps"], 1.0),
        "decoder_invalid_static_rate": last["invalid"] / max(last["steps"], 1.0),
        "decoder_epochs": float(epoch),
    }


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


def _make_controller(config: dict, system_path: Path, device: torch.device):
    from .pogema_integration import TokenLMAPFConfig, TokenLMAPFInference

    evaluation = config.get("evaluation", {}) or {}
    return TokenLMAPFInference(TokenLMAPFConfig(
        name="TokenLMAPF",
        tokenizer_path="",
        policy_path="",
        system_path=str(system_path),
        patch_radius=int(config["data"]["patch_radius"]),
        inference_threads=int(evaluation.get("inference_threads", 1)),
        device=str(evaluation.get("inference_device", device)),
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
    jobs = list(_native_jobs(config, start_offset=0, count=int(episodes), agent_counts=agent_counts))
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
            seed=int(scenario.get("seed", config["seed"])) + seed_offset,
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
        seed=int(scenario.get("seed", config["seed"])) + seed_offset,
        with_animation=False,
    )))
    controller = _make_controller(config, Path(system_path), device)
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

    jobs = list(_native_jobs(config, start_offset=0, count=int(episodes), agent_counts=agent_counts))
    if not jobs:
        return []
    workers = max(1, min(int(workers), len(jobs)))
    sampling = str(sampling or (config.get("online", {}) or {}).get("anchor_sampling", "random"))
    stop_when_full = sampling in {"early_stop", "prefix"}
    per_job_budget = max(1, math.ceil(int(max_anchors) / len(jobs))) if stop_when_full else None
    args = [
        (
            config, str(Path(system_path).resolve()), str(device), job_index, len(jobs), job,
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
            **{f"decoder_{k}": v for k, v in decoder_metrics.items() if k not in {"method", "architecture"}},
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
            "decoder_loss": row.get("decoder_decoder_loss", 0.0),
            "decoder_progress": row.get("decoder_decoder_progress_reward", 0.0),
            "decoder_invalid_static": row.get("decoder_decoder_invalid_static_rate", 0.0),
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
    online = cfg.get("online", {}) or {}
    rollout_episodes = int(online.get("rollout_episodes", 2))
    anchors_per_iteration = int(online.get("anchors_per_iteration", 64))
    branch_horizon = int(online.get("branch_horizon", 24))
    rollout_workers = int(online.get("rollout_workers", 1))
    branch_workers = int(online.get("branch_workers", 0))
    anchor_sampling = str(online.get("anchor_sampling", "random"))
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
        raise RuntimeError("no anchors collected for decoder RL")
    branches = build_expert_branches(
        anchors, branch_horizon, event_min_len, radius, device, twin,
        workers=branch_workers, progress=bool(online.get("progress", True)),
    )
    metrics = _environment_decoder_rl_update(system, twin, branches, cfg, device, seed)
    system.to(device).eval()
    _save_system(system, twin, checkpoint_path)
    result = {
        "method": method,
        "architecture": "online_dual",
        "n_anchors": len(anchors),
        "n_segments": sum(branch["n_segments"] for branch in branches),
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
    rollout_episodes = int(online.get("rollout_episodes", 2))
    anchors_per_iteration = int(online.get("anchors_per_iteration", 64))
    branch_horizon = int(online.get("branch_horizon", 24))
    high_epochs = int(online.get("high_epochs", 1))
    policy_max_epochs = int(online.get("policy_max_epochs", max(high_epochs, 1)))
    policy_min_epochs = int(online.get("policy_min_epochs", 1))
    policy_patience = int(online.get("policy_patience", 2))
    policy_min_delta = float(online.get("policy_min_delta", 1e-4))
    batch_size = int(online.get("batch_size", 16))
    rollout_workers = int(online.get("rollout_workers", 1))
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

