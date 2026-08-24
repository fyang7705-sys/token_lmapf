from __future__ import annotations

import csv
import json
import random
import re
import typing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import typing_extensions
import yaml
from tqdm.auto import tqdm


# Process-local only. Workers never share controller state with one another;
# a cached token controller is reset before every independent evaluation task.
_EVALUATION_TOKEN_CONTROLLER_CACHE: dict[tuple[object, ...], object] = {}


def _online_view_rows(rows: list[dict]) -> list[dict]:
    """Adapt native episode rows to the result schema expected by run_views."""
    return [
        {
            "algorithm": row["controller"],
            "env_grid_search": {
                "num_agents": int(row["num_agents"]),
                "map_name": row["map_name"],
                "scenario_index": int(row["scenario_index"]),
            },
            "metrics": {
                "avg_throughput": float(row["metrics"].get("avg_throughput", 0.0)),
                "runtime": float(row["metrics"].get("runtime", 0.0)),
            },
        }
        for row in rows
    ]


def _write_online_views(rows: list[dict], run_dir: Path) -> None:
    """Plot online throughput and runtime scaling through pogema-toolbox."""
    if not rows:
        return
    # Native evaluations commonly run headless (CI/remote shells).  Select a
    # file-only backend before pogema-toolbox imports pyplot; otherwise a
    # missing Tk installation can make a completed evaluation fail while
    # writing its summary figures.
    import matplotlib

    matplotlib.use("Agg", force=True)
    # pogema-toolbox 0.1.1 with Pydantic 1.9 cannot resolve the newer
    # backported Literal used by MultiPlotView. The stdlib Literal is fully
    # compatible with the unchanged run_views implementation.
    typing_extensions.Literal = typing.Literal
    from pogema_toolbox.evaluator import run_views

    agent_counts = sorted({int(row["num_agents"]) for row in rows})
    common = {
        "type": "plot",
        "name": "",
        "remove_title": True,
        "x": "num_agents",
        "by": "algorithm",
        "width": 3.5,
        "height": 2.6,
        "line_width": 2.0,
        "markers": True,
        "line_types": True,
        "ticks": agent_counts,
        "error_bar": ("ci", 95),
        "legend_loc": "best",
        "extension": "pdf",
    }
    views = {
        "results_views": {
            "online_throughput_by_agents": {**common, "y": "avg_throughput"},
            # ``runtime`` is run_controller's online timing and excludes the
            # separately recorded initialization/precompute timing.
            "online_runtime_by_agents": {**common, "y": "runtime"},
        }
    }
    run_views(_online_view_rows(rows), views, eval_dir=run_dir / "figures")

def _held_out_splits(data_cfg: dict, total: int | None = None) -> dict[str, tuple[int, int]]:
    train = int(data_cfg.get("train_episodes", 20))
    val = int(data_cfg.get("val_episodes", 18))
    test = int(data_cfg.get("test_episodes", 18))
    if min(train, val, test) < 0:
        raise ValueError("data episode split counts must be non-negative")
    if total is None:
        return {"train": (0, train), "val": (train, val), "test": (train + val, test)}
    total = int(total)
    if total < val + test:
        raise ValueError(
            f"scenario pool too small for a tail val/test split: need at least "
            f"{val + test} scenarios, found {total}"
        )
    return {
        "train": (0, train),
        "val": (total - val - test, val),
        "test": (total - test, test),
    }


def _native_jobs(
    config: dict,
    *,
    start_offset: int | None = None,
    count: int | None = None,
    agent_counts: list[int] | None = None,
    tail: int | None = None,
    split: str | None = None,
):
    from .pogema_data import collection_experiments

    if split not in {None, "train", "val", "test"}:
        raise ValueError("native job split must be 'train', 'val', or 'test'")
    if split is not None and (start_offset is not None or tail is not None):
        raise ValueError("native job split cannot be combined with start_offset or tail")
    agent_grid = (
        [int(value) for value in agent_counts]
        if agent_counts is not None
        else None
    )
    for experiment in collection_experiments(config):
        raw = yaml.safe_load(experiment["path"].read_text(encoding="utf-8"))
        maps = yaml.safe_load((experiment["path"].parent / "maps.yaml").read_text(encoding="utf-8"))
        scenarios = list(raw["scenarios"].values())
        if experiment["map_names"] is not None:
            scenarios = [scenario for scenario in scenarios if scenario["map_name"] in experiment["map_names"]]
        splits = _held_out_splits(config["data"], total=len(scenarios))
        test_start, _ = splits["test"]
        if split is not None:
            window_start, split_count = splits[split]
            window_count = split_count if count is None else int(count)
            if window_count < 0 or window_count > split_count:
                raise ValueError(
                    f"requested {window_count} scenarios from {split} split, "
                    f"which contains {split_count} for {experiment['name']}"
                )
        elif tail is not None:
            # Tail window: the last ``tail`` scenarios of the pool (like the
            # default eval test window). Keeps validation disjoint from any
            # start-offset training window without an explicit offset.
            if int(tail) > len(scenarios):
                raise ValueError(
                    f"tail window {tail} exceeds scenario pool size "
                    f"{len(scenarios)} for {experiment['name']}"
                )
            window_start = len(scenarios) - int(tail)
            window_count = int(tail)
        elif start_offset is None:
            window_start = test_start
            window_count = int(config["evaluation"]["episodes"])
        else:
            window_start = int(start_offset)
            window_count = int(config["evaluation"]["episodes"]) if count is None else int(count)
        first = experiment["scenario_offset"] + window_start
        selected = scenarios[first : first + window_count]
        if len(selected) != window_count:
            raise ValueError(
                f"not enough held-out scenarios for {experiment['name']}: "
                f"requested {window_count}, found {len(selected)}"
            )
        for num_agents in agent_grid or experiment["num_agents"]:
            for relative_index, scenario in enumerate(selected):
                yield experiment["name"], maps, first + relative_index, scenario, int(num_agents)


def _native_summary(rows: list[dict], requested_steps: int) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["controller"]].append(row)
    summary = {}
    for controller, group in grouped.items():
        throughputs = [float(row["metrics"].get("avg_throughput", 0.0)) for row in group]
        runtimes = [float(row["metrics"].get("runtime", 0.0)) for row in group]
        initialization_runtimes = [
            float(row["metrics"].get("controller_initialization_runtime", 0.0)) for row in group
        ]
        token_decisions = [float(row["metrics"].get("token_decisions", 0.0)) for row in group]
        def metric_mean(key: str) -> float:
            return float(np.mean([float(row["metrics"].get(key, 0.0)) for row in group])) if group else 0.0
        decision_reductions = [
            1.0 - decisions / max(requested_steps * int(row["num_agents"]), 1)
            for row, decisions in zip(group, token_decisions)
        ]
        summary[controller] = {
            "throughput": float(np.mean(throughputs)) if throughputs else 0.0,
            "throughput_std": float(np.std(throughputs)) if throughputs else 0.0,
            "runtime": float(np.mean(runtimes)) if runtimes else 0.0,
            "runtime_std": float(np.std(runtimes)) if runtimes else 0.0,
            "initialization_runtime": (
                float(np.mean(initialization_runtimes)) if initialization_runtimes else 0.0
            ),
            "guidance_precompute_runtime": metric_mean("token_guidance_precompute_runtime"),
            "decision_reduction": float(np.mean(decision_reductions)) if decision_reductions else 0.0,
            "policy_token_mean_length": metric_mean("token_policy_mean_length"),
            "stop_reissues": metric_mean("token_stop_reissues"),
            "wait_step_ratio": metric_mean("token_wait_step_ratio"),
            "policy_batches": metric_mean("token_policy_batches"),
            "oracle_rhcr_calls": metric_mean("token_oracle_rhcr_calls"),
            "oracle_latents_generated": metric_mean("token_oracle_latents_generated"),
            "oracle_runtime": metric_mean("token_oracle_runtime"),
            "environment_action_reverts": metric_mean("environment_action_reverts"),
            "reservation_rejections": metric_mean("token_reservation_rejections"),
            "pibt_resolutions": metric_mean("token_pibt_resolutions"),
            "pibt_failures": metric_mean("token_pibt_failures"),
            "pibt_runtime": metric_mean("token_pibt_runtime"),
            "episodes": len(group),
            "backend": (
                "pogema-benchmark-official"
                if any(row.get("backend") == "pogema-benchmark-official" for row in group)
                else "pogema-benchmark-native"
            ),
        }
    return summary


def _native_animation_path(run_dir: Path, controller: str, experiment: str, scenario_index: int, num_agents: int, map_name: str) -> Path:
    safe_controller = re.sub(r"[^A-Za-z0-9_.-]+", "_", controller)
    safe_map = re.sub(r"[^A-Za-z0-9_.-]+", "_", map_name)
    return run_dir / "visualizations" / f"{safe_controller}-{experiment}-{scenario_index:03d}-a{num_agents}-{safe_map}.svg"


def _make_evaluation_token_controller(
    run_dir: Path,
    config: dict,
    device_name: str,
    *,
    code_source: str = "policy",
    oracle_duration: str = "segment",
    shuffle_mode: str = "both",
):
    """Construct one process-local Token-LMAPF inference controller."""
    from .pogema_integration import TokenLMAPFConfig, TokenLMAPFInference

    evaluation = config["evaluation"]
    method = "event"
    oracle = evaluation.get("oracle", {}) or {}
    system_path = evaluation.get("system_path", "")
    if system_path:
        system_path = str(
            (run_dir / system_path) if not Path(system_path).is_absolute() else Path(system_path)
        )
    return TokenLMAPFInference(TokenLMAPFConfig(
        name="TokenLMAPF",
        tokenizer_path=str(run_dir / "models" / f"tokenizer_{method}.pt"),
        policy_path=str(run_dir / "models" / f"policy_{method}.pt"),
        system_path=system_path,
        patch_radius=int(config["data"]["patch_radius"]),
        inference_threads=int(evaluation.get("inference_threads", 1)),
        device=device_name,
        stop_threshold=float(evaluation.get("stop_threshold", 0.5)),
        decode_legality_mask=bool(evaluation.get("decode_legality_mask", False)),
        goal_visible_override=bool(evaluation.get("goal_visible_override", False)),
        goal_visible_bias=float(evaluation.get("goal_visible_bias", 5.0)),
        token_commit_cap=evaluation.get("token_commit_cap"),
        fill_congestion_weight=float(evaluation.get("fill_congestion_weight", 0.0)),
        soft_collision=bool(evaluation.get("soft_collision", False)),
        reset_recurrent_on_task=bool(evaluation.get("reset_recurrent_on_task", False)),
        code_source=code_source,
        random_latent_seed=int(evaluation.get("random_latent_seed", config["seed"])),
        oracle_duration=oracle_duration,
        oracle_test_agents=oracle.get("test_agents"),
        oracle_seed=int(oracle.get("seed", config["seed"])),
        oracle_min_len=int(oracle.get("min_len", 3)),
        shuffle_mode=str(shuffle_mode),
        shuffle_delta_geo=int(oracle.get("shuffle_delta_geo", 7)),
        shuffle_delta_coord=int(oracle.get("shuffle_delta_coord", 5)),
    ))


def _run_online_evaluation_task(task: dict) -> dict:
    """Run one flattened ``(benchmark job, controller)`` evaluation task.

    This is module-level deliberately: Windows uses ``spawn`` for the process
    pool, so nested factories/controllers would not be pickleable.
    """
    from pogema import AnimationConfig

    from .pogema_benchmark import _load_benchmark, _map_size, run_controller, wrap_global_guidance
    from .pogema_data import _register_maps_once, build_expert

    config = task["config"]
    run_dir = Path(task["run_dir"])
    experiment, maps, scenario_index, scenario, num_agents = task["job"]
    controller_spec = task["controller"]
    evaluation = config["evaluation"]
    steps = int(evaluation["steps"])
    patch_radius = int(config["data"]["patch_radius"])
    controller_name = controller_spec["name"]
    animation = bool(evaluation.get("animation", False))

    benchmark_root = Path(config.get("pogema", {}).get("benchmark_root", "pogema-benchmark"))
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    _register_maps_once(registry, maps)
    starts = scenario["agents_xy"][:num_agents]
    target_streams = scenario["targets_xy"][:num_agents]
    targets = [stream[0] for stream in target_streams]
    possible_targets = sorted({tuple(position) for stream in target_streams for position in stream})
    env_config = Environment(
        name="Environment",
        size=_map_size(maps[scenario["map_name"]]),
        map_name=scenario["map_name"],
        agents_xy=starts,
        targets_xy=targets,
        possible_targets_xy=possible_targets,
        num_agents=num_agents,
        max_episode_steps=steps,
        obs_radius=patch_radius,
        observation_type="POMAPF",
        collision_system="soft",
        on_target="restart",
        seed=int(scenario.get("seed", config["seed"])),
        with_animation=animation,
    )
    env = wrap_global_guidance(create_env_base(env_config))
    if controller_spec["kind"] == "rhcr":
        controller = build_expert(config)[1]
    else:
        code_source = controller_spec.get("code_source", "policy")
        oracle_duration = controller_spec.get("oracle_duration", "segment")
        shuffle_mode = controller_spec.get("shuffle_mode", "both")
        cache_key = (
            str(run_dir), task["device"], controller_name,
            code_source, oracle_duration, shuffle_mode,
            bool(evaluation.get("soft_collision", False)),
        )
        controller = _EVALUATION_TOKEN_CONTROLLER_CACHE.get(cache_key)
        if controller is None:
            controller = _make_evaluation_token_controller(
                run_dir, config, task["device"], code_source=code_source,
                oracle_duration=oracle_duration, shuffle_mode=shuffle_mode,
            )
            _EVALUATION_TOKEN_CONTROLLER_CACHE[cache_key] = controller
    oracle = evaluation.get("oracle", {}) or {}
    if (
        controller_spec.get("code_source") != "random"
        and controller_name != "RHCR-Latent-Decoder"
        and oracle.get("enabled", False)
        and oracle.get("randomize_test_agent", True)
    ):
        identity = random.Random(
            int(scenario.get("seed", config["seed"])) + scenario_index
        ).randrange(num_agents)
        if hasattr(controller, "set_token_agents"):
            controller.set_token_agents([identity])
    if hasattr(controller, "set_random_latent_seed"):
        controller.set_random_latent_seed(
            int(evaluation.get("random_latent_seed", config["seed"]))
            + int(scenario.get("seed", config["seed"]))
            + int(scenario_index) * 1_000_003
            + int(num_agents) * 97
        )
    if hasattr(controller, "reset_states"):
        controller.reset_states()
    metrics, execution = run_controller(env, controller, steps)
    row = {
        "controller": controller_name,
        "experiment": experiment,
        "scenario_index": scenario_index,
        "map_name": scenario["map_name"],
        "map_type": experiment,
        "num_agents": num_agents,
        "metrics": metrics,
        "execution": execution,
    }
    animation_path = None
    if animation:
        path = _native_animation_path(
            run_dir, controller_name, experiment, scenario_index, num_agents, scenario["map_name"]
        )
        env.save_animation(str(path), AnimationConfig(save_every_idx_episode=None))
        animation_path = str(path.relative_to(run_dir))
    return {"task_index": task["task_index"], "row": row, "animation": animation_path}


def run_online_evaluation(run_dir: Path, config: dict, device: torch.device) -> dict:
    """Evaluate RHCR and Token-LMAPF in the native POGEMA benchmark environment."""
    method = "event"
    evaluation = config["evaluation"]
    steps = int(evaluation["steps"])
    animation = bool(evaluation.get("animation", False))
    if animation:
        (run_dir / "visualizations").mkdir(parents=True, exist_ok=True)

    def make_token_controller(
        code_source: str = "policy", oracle_duration: str = "segment",
        shuffle_mode: str = "both",
    ):
        sft_policy = bool(evaluation.get("sft_policy", False))
        policy_path = (
            run_dir / "models" / f"policy_{method}.pt" if sft_policy
            else run_dir / "models" / f"policy_{method}.pt"
        )
        oracle = evaluation.get("oracle", {}) or {}
        # Online-dual evaluation (docs/onlineML.md): when system_path is set
        # the controller loads the dual-GRU system checkpoint instead of the
        # legacy tokenizer+policy pair. Oracle/shuffled rows work the same —
        # the oracle codes come from the frozen twin tokenizer, and code
        # perturbations are applied before the system's decoder.
        system_path = evaluation.get("system_path", "")
        if system_path:
            system_path = str((run_dir / system_path) if not Path(system_path).is_absolute() else Path(system_path))
        return TokenLMAPFInference(TokenLMAPFConfig(
            name="TokenLMAPF",
            tokenizer_path=str(run_dir / "models" / f"tokenizer_{method}.pt"),
            policy_path=str(policy_path),
            system_path=system_path,
            patch_radius=patch_radius,
            inference_threads=int(evaluation.get("inference_threads", 1)),
            device=str(evaluation.get("inference_device", device)),
            # The stop head decides when a running token ends; the decision
            # happens at the first tick after a stop fires (idle = decision).
            stop_threshold=float(evaluation.get("stop_threshold", 0.5)),
            decode_legality_mask=bool(evaluation.get("decode_legality_mask", False)),
            goal_visible_override=bool(evaluation.get("goal_visible_override", False)),
            goal_visible_bias=float(evaluation.get("goal_visible_bias", 5.0)),
            token_commit_cap=evaluation.get("token_commit_cap"),
            fill_congestion_weight=float(evaluation.get("fill_congestion_weight", 0.0)),
            soft_collision=bool(evaluation.get("soft_collision", False)),
            # Oracle evaluation: code_source replaces the policy's
            # code with RHCR-encoded oracle codes (or a shuffled ablation),
            # oracle_duration "segment"/"stop" selects 2A/2B, and
            # oracle_test_agents restricts the token chain to a subset while
            # RHCR runs the rest (mixed environment). shuffle_mode selects
            # the deterministic code derangement for the shuffled rows.
            code_source=code_source,
            random_latent_seed=int(evaluation.get("random_latent_seed", config["seed"])),
            oracle_duration=oracle_duration,
            oracle_test_agents=oracle.get("test_agents"),
            oracle_seed=int(oracle.get("seed", config["seed"])),
            oracle_min_len=int(oracle.get("min_len", 3)),
            shuffle_mode=str(shuffle_mode),
            shuffle_delta_geo=int(oracle.get("shuffle_delta_geo", 7)),
            shuffle_delta_coord=int(oracle.get("shuffle_delta_coord", 5)),
        ))

    requested_baselines = evaluation.get("baselines", ["RHCR"])
    if isinstance(requested_baselines, str):
        requested_baselines = [value.strip() for value in requested_baselines.split(",")]
    requested_baselines = {str(value) for value in requested_baselines}
    # Only serializable specs cross the process boundary; each task builds a
    # fresh process-local controller with episode-local state.
    controller_factories: list[dict] = []
    if "RHCR" in requested_baselines:
        controller_factories.append({"name": "RHCR", "kind": "rhcr"})
    controller_factories.append({"name": f"Token-{method}", "kind": "token"})
    if "Random-Latent-Decoder" in requested_baselines:
        controller_factories.append({
            "name": "Random-Latent-Decoder", "kind": "token",
            "code_source": "random",
        })
    if "RHCR-Latent-Decoder" in requested_baselines:
        # Diagnostic baseline: replace only policy-net's latent with the
        # posterior mean of a fresh RHCR segment. Token lifetime still comes
        # from the same policy termination head, while decoder and execution
        # machinery are identical to Token-event.
        controller_factories.append({
            "name": "RHCR-Latent-Decoder", "kind": "token",
            "code_source": "oracle", "oracle_duration": "stop",
        })
    oracle = evaluation.get("oracle", {}) or {}
    if oracle.get("enabled", False):
        # Oracle upper bound: RHCR-encoded codes executed by the
        # frozen stepwise decoder — 2A expert-segment duration, 2B frozen
        # SFT stop — plus the shuffled-code semantics ablation. Experiment
        # 2.1 replaces the intra-batch shuffled row with deterministic code
        # derangement rows (oracle.shuffle_modes: [geo, coord, both, ...]);
        # without that list the legacy single "Shuffled" row is kept.
        controller_factories.append({
            "name": "Oracle-A", "kind": "token",
            "code_source": "oracle", "oracle_duration": "segment",
        })
        controller_factories.append({
            "name": "Oracle-B", "kind": "token",
            "code_source": "oracle", "oracle_duration": "stop",
        })
        shuffle_modes = oracle.get("shuffle_modes")
        if shuffle_modes:
            for shuffle_mode in shuffle_modes:
                controller_factories.append({
                    "name": f"Shuffled-{str(shuffle_mode).capitalize()}", "kind": "token",
                    "code_source": "shuffled", "oracle_duration": "segment",
                    "shuffle_mode": str(shuffle_mode),
                })
        # else:
        #     shuffled = make_token_controller("shuffled", "segment")
        #     controller_factories.append(("Shuffled", lambda: shuffled))
    rows: list[dict] = []
    animations: list[str] = []
    jobs = list(_native_jobs(config))
    # CPU workers avoid creating competing CUDA contexts by default. A caller
    # can explicitly set ``evaluation.worker_device: cuda`` for a sufficiently
    # large multi-process GPU setup.
    task_device = str(evaluation.get("worker_device", evaluation.get("inference_device", device)))
    tasks = [
        {
            "task_index": task_index,
            "config": config,
            "run_dir": str(run_dir.resolve()),
            "device": task_device,
            "job": job,
            "controller": controller_spec,
        }
        for task_index, (job, controller_spec) in enumerate(
            (job, controller_spec) for job in jobs for controller_spec in controller_factories
        )
    ]
    worker_count = max(1, min(int(evaluation.get("workers", 4)), len(tasks))) if tasks else 1
    completed: list[dict] = []
    progress = tqdm(total=len(tasks), desc=f"Native POGEMA evaluation x{worker_count}", unit="controller-scenario")
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        futures = {pool.submit(_run_online_evaluation_task, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                completed.append(future.result())
            except Exception as exc:
                job = task["job"]
                controller_name = task["controller"]["name"]
                raise RuntimeError(
                    f"evaluation task failed: controller={controller_name}, "
                    f"experiment={job[0]}, scenario={job[2]}, agents={job[4]}"
                ) from exc
            progress.update(1)
    completed.sort(key=lambda result: result["task_index"])
    rows.extend(result["row"] for result in completed)
    animations.extend(result["animation"] for result in completed if result["animation"] is not None)
    if "Follower" in requested_baselines:
        from .pogema_data import collection_experiments

        benchmark_root = Path(config.get("pogema", {}).get("benchmark_root", "pogema-benchmark"))
        follower_by_experiment = {}
        for item in collection_experiments(config):
            follower_path = benchmark_root / "raw_data_LMAPF" / item["path"].parent.name / "Follower.json"
            if not follower_path.exists():
                raise FileNotFoundError(f"official Follower baseline not found: {follower_path}")
            official = json.loads(follower_path.read_text(encoding="utf-8"))
            follower_by_experiment[item["name"]] = {
                (int(row["env_grid_search"]["seed"]), int(row["env_grid_search"]["num_agents"])): row
                for row in official
            }
        for experiment, _, scenario_index, scenario, num_agents in jobs:
            key = (int(scenario.get("seed", config["seed"])), int(num_agents))
            record = follower_by_experiment[experiment].get(key)
            if record is None:
                continue
            rows.append({
                "controller": "Follower",
                "experiment": experiment,
                "scenario_index": scenario_index,
                "map_name": scenario["map_name"],
                "map_type": experiment,
                "num_agents": num_agents,
                "metrics": record["metrics"],
                "execution": {"steps": steps},
                "backend": "pogema-benchmark-official",
            })
    progress.close()
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "online_native_episodes.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    flat_rows = [
        {
            "controller": row["controller"],
            "episode_id": f"{row['experiment']}:{row['scenario_index']}:{row['num_agents']}:{row['map_name']}",
            "map_type": row["map_type"],
            "experiment": row["experiment"],
            "scenario_index": row["scenario_index"],
            "map_name": row["map_name"],
            "num_agents": row["num_agents"],
            "throughput": float(row["metrics"].get("avg_throughput", 0.0)),
            "runtime": float(row["metrics"].get("runtime", 0.0)),
            "initialization_runtime": float(
                row["metrics"].get("controller_initialization_runtime", 0.0)
            ),
            "guidance_precompute_runtime": float(
                row["metrics"].get("token_guidance_precompute_runtime", 0.0)
            ),
            "decisions_per_agent_step": float(row["metrics"].get("token_decisions", 0.0)) / max(steps * row["num_agents"], 1),
            "decision_reduction": 1.0 - float(row["metrics"].get("token_decisions", 0.0)) / max(steps * row["num_agents"], 1),
            "policy_token_commits": float(row["metrics"].get("token_policy_commit_count", 0.0)),
            "policy_token_mean_length": float(row["metrics"].get("token_policy_mean_length", 0.0)),
            "stop_reissues": float(row["metrics"].get("token_stop_reissues", 0.0)),
            "wait_steps": float(row["metrics"].get("token_wait_steps", 0.0)),
            "wait_step_ratio": float(row["metrics"].get("token_wait_step_ratio", 0.0)),
            "policy_batches": float(row["metrics"].get("token_policy_batches", 0.0)),
            "oracle_rhcr_calls": float(row["metrics"].get("token_oracle_rhcr_calls", 0.0)),
            "oracle_latents_generated": float(
                row["metrics"].get("token_oracle_latents_generated", 0.0)
            ),
            "oracle_runtime": float(row["metrics"].get("token_oracle_runtime", 0.0)),
            "environment_action_reverts": float(row["metrics"].get("environment_action_reverts", 0.0)),
            "reservation_rejections": float(row["metrics"].get("token_reservation_rejections", 0.0)),
            "pibt_resolutions": float(row["metrics"].get("token_pibt_resolutions", 0.0)),
            "pibt_failures": float(row["metrics"].get("token_pibt_failures", 0.0)),
            "pibt_runtime": float(row["metrics"].get("token_pibt_runtime", 0.0)),
        }
        for row in rows
    ]
    columns = list(flat_rows[0]) if flat_rows else []
    with (metrics_dir / "online_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat_rows)
    _write_online_views(rows, run_dir)
    summary = _native_summary(rows, steps)
    (metrics_dir / "online_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if animation:
        (metrics_dir / "online_animations.json").write_text(json.dumps({"svgs": animations}, indent=2), encoding="utf-8")
    return summary
