"""Tick-aligned online policy imitation from a persistent RHCR teacher."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from .constants import WAIT, action_from_positions
from .data import _boundary
from .dynamic_models import OnlineDualToken, load_dynamic_policy, load_dynamic_tokenizer, load_online_dual
from .geometry import distance_field, distance_patch_from_field, extract_patch, mark_target_patch


def _agent_frame(grid, positions, targets, agent, radius, field):
    side = 2 * radius + 1
    position = positions[agent]
    patch = mark_target_patch(
        extract_patch(grid, position, radius), position, targets[agent], radius,
    )
    dynamic = np.zeros((side, side), dtype=np.float32)
    for other, other_position in enumerate(positions):
        if other == agent:
            continue
        row = int(other_position[0]) - int(position[0]) + radius
        column = int(other_position[1]) - int(position[1]) + radius
        if 0 <= row < side and 0 <= column < side:
            dynamic[row, column] = 1.0
    guidance = distance_patch_from_field(field, position, radius)
    return np.stack((patch, dynamic, guidance)).astype(np.float32)


def _make_controller(
    config, checkpoint, device, inference_threads=None, inference_device=None,
):
    from .pogema_integration import TokenLMAPFConfig, TokenLMAPFInference

    evaluation = config["evaluation"]
    return TokenLMAPFInference(TokenLMAPFConfig(
        name="TokenLMAPF", tokenizer_path="", policy_path="",
        system_path=str(checkpoint), patch_radius=int(config["data"]["patch_radius"]),
        inference_threads=int(evaluation.get("inference_threads", 1) if inference_threads is None else inference_threads),
        device=str(evaluation.get("inference_device", device) if inference_device is None else inference_device),
        fill_congestion_weight=float(evaluation.get("fill_congestion_weight", 0.5)),
        reset_recurrent_on_task=bool(evaluation.get("reset_recurrent_on_task", False)),
        random_latent_seed=int(evaluation.get("random_latent_seed", config["seed"])),
    ))


def _remaining_streams(streams, progress):
    return [[tuple(point) for point in stream[index:]] for stream, index in zip(streams, progress)]


def _first_event(actions, states, stream, grid, max_len, event_min_len):
    actions = [int(action) for action in actions[:max_len]]
    states = [tuple(point) for point in states[: len(actions) + 1]]
    targets = []
    target_index = 0
    for tick in range(len(actions)):
        targets.append(tuple(stream[target_index]))
        if states[tick + 1] == tuple(stream[target_index]) and target_index + 1 < len(stream):
            target_index += 1
    end = len(actions)
    for tick in range(1, len(actions)):
        if _boundary(actions, states, targets, grid, 0, tick, max_len, event_min_len) is not None:
            end = tick
            break
    return actions[:end]


def _validate_joint_plan(actual_positions, planned_states):
    if any(tuple(path[0]) != tuple(actual_positions[agent]) for agent, path in enumerate(planned_states)):
        raise RuntimeError("teacher path does not start at the queried actual state")
    horizon = min(len(path) for path in planned_states)
    for tick in range(horizon):
        occupied = [tuple(path[tick]) for path in planned_states]
        if len(set(occupied)) != len(occupied):
            raise RuntimeError("teacher returned a vertex conflict")
        if tick == 0:
            continue
        for left in range(len(planned_states)):
            for right in range(left + 1, len(planned_states)):
                if (tuple(planned_states[left][tick - 1]) == tuple(planned_states[right][tick])
                        and tuple(planned_states[right][tick - 1]) == tuple(planned_states[left][tick])):
                    raise RuntimeError("teacher returned an edge-swap conflict")


def _collect_job(payload):
    config, checkpoint, job, job_index, seed_offset = payload
    from rhcr_cpp.rhcr import RHCRTeacher
    from .pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
    from .pogema_data import _register_maps_once

    torch.set_num_threads(1)
    policy_il = config["policy_il"]
    steps = int(policy_il["rollout_steps"])
    radius = int(config["data"]["patch_radius"])
    max_len = int(config["data"]["max_segment_len"])
    event_min_len = int(config["data"].get("event_min_len", 3))
    experiment, maps, scenario_index, scenario, num_agents = job
    create_env_base, Environment, registry = _load_benchmark(Path(config["pogema"]["benchmark_root"]))
    _register_maps_once(registry, maps)
    starts = scenario["agents_xy"][:num_agents]
    raw_streams = scenario["targets_xy"][:num_agents]
    targets = [stream[0] for stream in raw_streams]
    env = wrap_global_guidance(create_env_base(Environment(
        name="Environment", size=_map_size(maps[scenario["map_name"]]),
        map_name=scenario["map_name"], agents_xy=starts, targets_xy=targets,
        possible_targets_xy=sorted({tuple(point) for stream in raw_streams for point in stream}),
        num_agents=num_agents, max_episode_steps=steps, obs_radius=radius,
        observation_type="POMAPF", collision_system="soft", on_target="restart",
        seed=int(scenario.get("seed", config["seed"])) + seed_offset + job_index,
        with_animation=False,
    )))
    observations, _ = env.reset()
    offset = np.asarray(observations[0]["global_target_xy"]) - np.asarray(raw_streams[0][0])
    streams = [
        [tuple((np.asarray(point) + offset).tolist()) for point in stream]
        for stream in raw_streams
    ]
    controller = _make_controller(
        config, Path(checkpoint), torch.device("cpu"),
        inference_threads=1, inference_device="cpu",
    )
    controller.reset_states()
    controller.prepare(observations)
    grid = np.asarray(observations[0]["global_obstacles"], dtype=np.uint8)
    teacher = RHCRTeacher(
        planning_window=policy_il["teacher_planning_window"],
        time_limit=policy_il["teacher_time_limit"],
        retry_time_limit=policy_il["teacher_retry_time_limit"],
    )
    teacher.init_static(grid, sorted({tuple(point) for stream in streams for point in stream}))

    side = 2 * radius + 1
    frames = np.empty((num_agents, steps, 3, side, side), dtype=np.float16)
    labels = np.empty((num_agents, steps), dtype=np.int8)
    prefixes = np.full((num_agents, steps, max_len), WAIT, dtype=np.int8)
    lengths = np.empty((num_agents, steps), dtype=np.int8)
    forced = np.zeros((num_agents, steps), dtype=np.bool_)
    progress = [0] * num_agents
    rewards = dones = info = None
    metric_rows = []
    for tick in range(steps):
        actual = [tuple(int(v) for v in obs["global_xy"]) for obs in observations]
        current_targets = [tuple(int(v) for v in obs["global_target_xy"]) for obs in observations]
        for agent in range(num_agents):
            field = distance_field(grid, current_targets[agent])
            frames[agent, tick] = _agent_frame(
                grid, actual, current_targets, agent, radius, field,
            ).astype(np.float16)

        policy_actions = controller.act(observations, rewards, dones, info)
        remaining = _remaining_streams(streams, progress)
        try:
            result = teacher.plan(actual, remaining)
            _validate_joint_plan(actual, result["planned_states"])
            first_actions = result["first_actions"]
            for agent in range(num_agents):
                if int(first_actions[agent]) != action_from_positions(
                    actual[agent], tuple(result["planned_states"][agent][1]),
                ):
                    raise RuntimeError("teacher first action is not aligned with the queried state")
                prefix = _first_event(
                    result["action_prefixes"][agent], result["planned_states"][agent],
                    remaining[agent], grid, max_len, event_min_len,
                )
                if not prefix:
                    raise RuntimeError("teacher returned an empty event segment")
                labels[agent, tick] = int(first_actions[agent])
                prefixes[agent, tick, : len(prefix)] = prefix
                lengths[agent, tick] = len(prefix)
        except RuntimeError:
            return None
        forced[:, tick] = [agent in controller.last_forced_reissues for agent in range(num_agents)]
        metric_rows.append(dict(result["metrics"]))

        observations, rewards, terminated, truncated, info = env.step(policy_actions)
        dones = [bool(a or b) for a, b in zip(terminated, truncated)]
        for agent, reward in enumerate(rewards):
            if float(reward) > 0 and progress[agent] + 1 < len(streams[agent]):
                progress[agent] += 1
        if all(dones) and tick + 1 < steps:
            return None

    return {
        "job_key": f"{experiment}:{scenario_index}:{num_agents}",
        "frames": frames, "actions": labels, "prefixes": prefixes,
        "lengths": lengths, "forced_reissue": forced,
        "teacher_metrics": metric_rows,
    }


def collect_policy_jobs(config, checkpoint, seed_offset=0):
    from .evaluation import _native_jobs
    cfg = config["policy_il"]
    count = int(cfg["rollout_jobs_per_iteration"])
    pool_size = int(cfg.get("scenario_pool", config["data"]["train_episodes"]))
    candidates = list(_native_jobs(
        config, start_offset=0, count=pool_size,
        agent_counts=cfg.get("rollout_agent_counts"),
    ))
    rng = np.random.default_rng(int(config["seed"]) + int(seed_offset))
    rng.shuffle(candidates)
    payloads = [
        (config, str(Path(checkpoint).resolve()), job, index, seed_offset)
        for index, job in enumerate(candidates)
    ]
    workers = min(int(cfg["teacher_workers"]), len(payloads))
    jobs = []
    failed = 0
    progress = tqdm(total=count, desc="tick teacher jobs", leave=False)
    for start in range(0, len(payloads), workers):
        wave = payloads[start : start + workers]
        with ProcessPoolExecutor(max_workers=len(wave)) as pool:
            results = list(pool.map(_collect_job, wave))
        for result in results:
            if result is None:
                failed += 1
            else:
                jobs.append(result)
                progress.update(1)
                if len(jobs) == count:
                    break
        if len(jobs) == count:
            break
    progress.close()
    if len(jobs) != count:
        raise RuntimeError(f"collected {len(jobs)}/{count} complete policy-IL jobs")
    return jobs, failed


class JobReservoir:
    def __init__(self, capacity, seed):
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)
        self.seen = 0
        self.jobs = []

    def add(self, jobs):
        for job in jobs:
            self.seen += 1
            if len(self.jobs) < self.capacity:
                self.jobs.append(job)
                continue
            slot = int(self.rng.integers(self.seen))
            if slot < self.capacity:
                self.jobs[slot] = job

def _agent_samples(jobs):
    return [(job, agent) for job in jobs for agent in range(job["frames"].shape[0])]


def _pack_agent_samples(samples):
    """Materialize one mixed CPU tensor set before the training loop."""
    return TensorDataset(
        torch.from_numpy(np.stack([job["frames"][agent] for job, agent in samples], axis=0)),
        torch.from_numpy(np.stack([job["actions"][agent] for job, agent in samples], axis=0).astype(np.int64, copy=False)),
        torch.from_numpy(np.stack([job["prefixes"][agent] for job, agent in samples], axis=0).astype(np.int64, copy=False)),
        torch.from_numpy(np.stack([job["lengths"][agent] for job, agent in samples], axis=0).astype(np.int64, copy=False)),
        torch.from_numpy(np.stack([job["forced_reissue"][agent] for job, agent in samples], axis=0)),
    )


@torch.no_grad()
def _posterior_latents(twin, frames, prefixes, lengths):
    _, states, spatial = twin.shared_context.unroll(
        frames, return_states=True, return_spatial=True,
    )
    batch, ticks = frames.shape[:2]
    return twin.intent_encoder(
        states.reshape(batch * ticks, -1),
        spatial.reshape(batch * ticks, *spatial.shape[2:]),
        prefixes.reshape(batch * ticks, -1),
        lengths.reshape(-1),
    ).reshape(batch, ticks, -1)


def _train_once(system, twin, current_jobs, history_jobs, optimizer, device, cfg):
    samples = _agent_samples(current_jobs)
    historical = _agent_samples(history_jobs)
    fraction = float(cfg["history_fraction"])
    history_count = int(round(len(samples) * fraction / (1.0 - fraction)))
    if historical and history_count:
        indices = torch.randint(len(historical), (history_count,)).tolist()
        samples.extend(historical[index] for index in indices)
    names = ("loss", "behavior_action_loss", "latent_consistency_loss", "issuance_cost", "action_accuracy")
    totals = {name: 0.0 for name in names}
    batches = 0
    system.train()
    system.decoder_backbone.eval()
    system.gru_l.eval()
    system.latent_decoder.eval()
    dataset = _pack_agent_samples(samples)
    loader_workers = int(cfg.get("prefetch_workers", 0))
    loader_kwargs = {
        "batch_size": int(cfg["agent_batch_size"]),
        "shuffle": True,
        "num_workers": loader_workers,
        "pin_memory": bool(cfg.get("pin_memory", True)) and device.type == "cuda",
        "drop_last": False,
    }
    if loader_workers > 0:
        loader_kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 2))
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)
    for frames, actions, prefixes, lengths, forced in loader:
        frames = frames.to(device, non_blocking=True).float()
        actions = actions.to(device, non_blocking=True)
        prefixes = prefixes.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        forced = forced.to(device, non_blocking=True)
        valid = torch.ones_like(forced)
        posterior = _posterior_latents(twin, frames, prefixes, lengths)
        optimizer.zero_grad(set_to_none=True)
        out = system.action_imitation_unroll(
            frames, actions, posterior, forced, valid,
            behavior_action_weight=cfg["behavior_action_weight"],
            latent_consistency_weight=cfg["latent_consistency_weight"],
            issuance_cost_weight=cfg["issuance_cost_weight"],
            stop_threshold=cfg.get("stop_threshold", 0.5),
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_([p for p in system.parameters() if p.requires_grad], 5.0)
        optimizer.step()
        for name in names:
            totals[name] += float(out[name].detach())
        batches += 1
    return {name: value / batches for name, value in totals.items()}


def _validation_throughput(config, checkpoint, device):
    from .evaluation import _native_jobs
    from .pogema_benchmark import _load_benchmark, _map_size, run_controller, wrap_global_guidance
    from .pogema_data import _register_maps_once

    cfg = config["policy_il"]
    start = int(config["data"]["train_episodes"])
    jobs = list(_native_jobs(
        config, start_offset=start, count=int(cfg.get("validation_jobs", 4)),
        agent_counts=cfg.get("validation_agent_counts", cfg.get("rollout_agent_counts")),
    ))
    create_env_base, Environment, registry = _load_benchmark(Path(config["pogema"]["benchmark_root"]))
    scores = []
    for _, maps, _, scenario, num_agents in jobs:
        _register_maps_once(registry, maps)
        streams = scenario["targets_xy"][:num_agents]
        env = wrap_global_guidance(create_env_base(Environment(
            name="Environment", size=_map_size(maps[scenario["map_name"]]), map_name=scenario["map_name"],
            agents_xy=scenario["agents_xy"][:num_agents], targets_xy=[stream[0] for stream in streams],
            possible_targets_xy=sorted({tuple(point) for stream in streams for point in stream}),
            num_agents=num_agents, max_episode_steps=int(cfg["rollout_steps"]),
            obs_radius=int(config["data"]["patch_radius"]), observation_type="POMAPF",
            collision_system="soft", on_target="restart", seed=int(scenario.get("seed", config["seed"])),
            with_animation=False,
        )))
        controller = _make_controller(config, checkpoint, device)
        metrics, _ = run_controller(env, controller, int(cfg["rollout_steps"]))
        scores.append(float(metrics["avg_throughput"]))
    return float(np.mean(scores))


def _teacher_summary(jobs, failed):
    rows = [row for job in jobs for row in job["teacher_metrics"]]
    candidates = int(sum(int(row["warm_start_candidates"]) for row in rows))
    retained = int(sum(int(row["warm_start_retained"]) for row in rows))
    return {
        "teacher_runtime": float(sum(float(row["runtime"]) for row in rows)),
        "warm_start_candidates": candidates,
        "warm_start_retained": retained,
        "warm_start_retention_rate": retained / max(candidates, 1),
        "conflict_replanned_agents": int(sum(int(row["conflict_replanned_agents"]) for row in rows)),
        "cold_retries": int(sum(bool(row["cold_retry"]) for row in rows)),
        "failed_jobs": int(failed),
    }


def run_policy_il_stage(
    system_path, tokenizer_path, policy_path, data_dir, run_dir, method, data_cfg,
    config, device, seed,
):
    del data_dir, data_cfg
    torch.manual_seed(int(seed) + 7)
    np.random.seed(int(seed) + 7)
    cfg = config["policy_il"]
    models_dir = Path(run_dir) / "models"
    metrics_dir = Path(run_dir) / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = models_dir / f"online_dual_action_il_{method}.pt"
    if Path(system_path).exists():
        system, twin = load_online_dual(str(Path(system_path).resolve()), device)
    else:
        twin = load_dynamic_tokenizer(str(Path(tokenizer_path).resolve()), device)
        policy = load_dynamic_policy(str(Path(policy_path).resolve()), device)
        system = OnlineDualToken(twin, policy).to(device)
    from .online_learning import _freeze_policy_il, _save_system
    _freeze_policy_il(system)
    twin.eval()
    for parameter in twin.parameters():
        parameter.requires_grad_(False)
    trainable = [parameter for parameter in system.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(cfg.get("learning_rate", 3e-4)))
    reservoir = JobReservoir(cfg["history_replay_jobs"], seed)
    _save_system(system.eval(), twin, checkpoint)
    best_throughput = _validation_throughput(config, checkpoint, device)
    best_state = {name: value.detach().cpu().clone() for name, value in system.state_dict().items()}
    best_iteration = 0
    history = [{"iteration": 0, "val_throughput": best_throughput}]
    latest_jobs = []
    failed_total = 0
    iterations = int(cfg.get("iterations", config.get("dual", {}).get("iterations", 1)))
    for iteration in range(1, iterations + 1):
        _save_system(system.eval(), twin, checkpoint)
        current, failed = collect_policy_jobs(config, checkpoint, seed_offset=iteration * 100_000)
        failed_total += failed
        train_metrics = _train_once(
            system, twin, current, reservoir.jobs, optimizer, device, cfg,
        )
        reservoir.add(current)
        _save_system(system.eval(), twin, checkpoint)
        throughput = _validation_throughput(config, checkpoint, device)
        row = {"iteration": iteration, "val_throughput": throughput, **train_metrics, **_teacher_summary(current, failed)}
        history.append(row)
        print(json.dumps({"stage": "policy_il", **row}))
        if throughput > best_throughput:
            best_throughput = throughput
            best_iteration = iteration
            best_state = {name: value.detach().cpu().clone() for name, value in system.state_dict().items()}
        latest_jobs = current
    system.load_state_dict(best_state)
    _save_system(system.eval(), twin, checkpoint)
    _save_system(system, twin, models_dir / "online_dual_online.pt")
    result = {
        "method": method, "best_iteration": best_iteration,
        "val_throughput": best_throughput, "iterations": history,
        "jobs": len(latest_jobs), "reservoir_jobs": len(reservoir.jobs),
        "failed_jobs": failed_total,
    }
    (metrics_dir / f"policy_il_{method}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
