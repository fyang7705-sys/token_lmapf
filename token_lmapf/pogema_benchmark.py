from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from .pogema_integration import TokenLMAPFConfig, TokenLMAPFInference
from .pogema_data import pogema_paths


def wrap_global_guidance(env):
    """Expose the same global static-map fields consumed by Follower's planner wrapper."""
    from gymnasium import Wrapper

    class GlobalGuidanceWrapper(Wrapper):
        def _augment(self, observations):
            grid = self.unwrapped.grid
            obstacles = np.asarray(grid.get_obstacles(), dtype=np.uint8)
            positions = [tuple(int(v) for v in point) for point in grid.get_agents_xy()]
            targets = [tuple(int(v) for v in point) for point in grid.get_targets_xy()]
            for obs, position, target in zip(observations, positions, targets):
                obs["global_obstacles"] = obstacles
                obs["global_xy"] = position
                obs["global_target_xy"] = target
            return observations

        def reset(self, **kwargs):
            observations, infos = self.env.reset(**kwargs)
            return self._augment(observations), infos

        def step(self, actions):
            observations, rewards, terminated, truncated, infos = self.env.step(actions)
            return self._augment(observations), rewards, terminated, truncated, infos

    return GlobalGuidanceWrapper(env)


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(args: argparse.Namespace, maps_path: Path, output: Path) -> Path:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unknown", True
    methods = ["event_prefix"]
    installed = {}
    for distribution in ("torch", "numpy", "pogema", "pogema-toolbox"):
        try:
            installed[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            pass
    manifest = {
        "git_revision": revision,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "packages": installed,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "inputs": {
            "experiment_sha256": _sha256(args.experiment),
            "maps_sha256": _sha256(maps_path),
            "model_sha256": {
                method: {
                    "tokenizer": _sha256(args.models_run / "models" / f"tokenizer_{method}.pt"),
                    "policy": _sha256(args.models_run / "models" / f"policy_{method}.pt"),
                }
                for method in methods
            },
        },
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def _load_benchmark(benchmark_root: Path):
    algorithms = benchmark_root / "algorithms"
    if str(algorithms) not in sys.path:
        sys.path.insert(0, str(algorithms))
    from create_env import create_env_base
    from pogema_toolbox.create_env import Environment
    from pogema_toolbox.registry import ToolboxRegistry
    return create_env_base, Environment, ToolboxRegistry


def _map_size(map_text: str) -> int:
    # Keep the Environment size calculation aligned with the parser used for
    # offline collection, including POGEMA's warehouse-specific symbols.
    from .pogema_data import parse_map

    return int(max(parse_map(map_text).shape))


def run_controller(env, controller, max_steps: int) -> tuple[dict, dict]:
    observations, infos = env.reset()
    rewards = dones = info = None
    initialization_start = time.perf_counter()
    if hasattr(controller, "prepare"):
        controller.prepare(observations)
    initialization_runtime = time.perf_counter() - initialization_start
    start = time.perf_counter()
    action_reverts = 0
    proposed_obstacle_hits = 0
    proposed_vertex_conflicts = 0
    proposed_edge_swaps = 0
    completed_steps = 0
    for _ in range(max_steps):
        actions = controller.act(observations, rewards, dones, info)
        actual_positions = [tuple(position) for position in env.unwrapped.grid.get_agents_xy()]
        moves = env.unwrapped.grid.config.MOVES
        proposed = [(position[0] + moves[action][0], position[1] + moves[action][1]) for position, action in zip(actual_positions, actions)]
        proposed_obstacle_hits += sum(int(env.unwrapped.grid.has_obstacle(*destination)) for destination in proposed)
        proposed_vertex_conflicts += len(proposed) - len(set(proposed))
        owner_by_position = {position: agent for agent, position in enumerate(actual_positions)}
        for agent, destination in enumerate(proposed):
            other = owner_by_position.get(destination)
            if other is not None and other > agent:
                proposed_edge_swaps += int(
                    proposed[other] == actual_positions[agent]
                    and actual_positions[agent] != actual_positions[other]
                )
        intended = list(actions)
        observations, rewards, terminated, truncated, info = env.step(actions)
        action_reverts += sum(before != after for before, after in zip(intended, actions))
        if hasattr(controller, "record_action_reverts"):
            controller.record_action_reverts(intended, actions)
        dones = [bool(a or b) for a, b in zip(terminated, truncated)]
        if hasattr(controller, "after_step"):
            controller.after_step(dones)
        completed_steps += 1
        if all(dones):
            break
    runtime = time.perf_counter() - start
    metrics = dict(info[0].get("metrics", {})) if isinstance(info, list) and info else {}
    metrics["runtime"] = runtime
    metrics["controller_initialization_runtime"] = initialization_runtime
    if hasattr(controller, "get_additional_info"):
        metrics.update(controller.get_additional_info())
    metrics["environment_action_reverts"] = float(action_reverts)
    metrics["proposed_obstacle_hits"] = float(proposed_obstacle_hits)
    metrics["proposed_vertex_conflicts"] = float(proposed_vertex_conflicts)
    metrics["proposed_edge_swaps"] = float(proposed_edge_swaps)
    return metrics, {"steps": int(getattr(controller, "clock", completed_steps))}


def _mean_std_ci(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std, 1.96 * std / math.sqrt(len(values))


def write_comparison(rows: list[dict], benchmark_root: Path, experiment: Path, baselines: list[str], output: Path) -> list[dict]:
    selected = {
        (row["env_grid_search"].get("seed"), row["env_grid_search"]["num_agents"])
        for row in rows
    }
    category = experiment.parent.name
    combined = list(rows)
    for baseline in baselines:
        path = benchmark_root / "raw_data_LMAPF" / category / f"{baseline}.json"
        if not path.exists():
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        combined.extend(
            record for record in records
            if (record["env_grid_search"].get("seed"), record["env_grid_search"].get("num_agents")) in selected
        )
    grouped: dict[str, list[dict]] = {}
    for row in combined:
        grouped.setdefault(row["algorithm"], []).append(row)
    summary = []
    for algorithm, group in sorted(grouped.items()):
        throughput = [float(row["metrics"].get("avg_throughput", 0.0)) for row in group]
        runtime = [float(row["metrics"].get("runtime", 0.0)) for row in group]
        initialization = [
            float(row["metrics"].get("controller_initialization_runtime", 0.0)) for row in group
        ]
        throughput_mean, throughput_std, throughput_ci95 = _mean_std_ci(throughput)
        runtime_mean, runtime_std, runtime_ci95 = _mean_std_ci(runtime)
        initialization_mean, _, _ = _mean_std_ci(initialization)
        summary.append({
            "algorithm": algorithm,
            "matched_runs": len(group),
            "avg_throughput": throughput_mean,
            "throughput_std": throughput_std,
            "throughput_ci95": throughput_ci95,
            "avg_runtime": runtime_mean,
            "runtime_std": runtime_std,
            "runtime_ci95": runtime_ci95,
            "avg_initialization_runtime": initialization_mean,
        })
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]) if summary else ["algorithm"])
        writer.writeheader()
        writer.writerows(summary)
    return combined


def _load_test_metrics(models_run: Path, method: str) -> dict:
    metrics_dir = models_run / "metrics"
    recheck = metrics_dir / f"tokenizer_{method}_recheck.json"
    original = metrics_dir / f"tokenizer_{method}.json"
    path = recheck if recheck.exists() else original
    return json.loads(path.read_text(encoding="utf-8")).get("test", {}) if path.exists() else {}



def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Token-LMAPF on pogema-benchmark scenarios")
    parser.add_argument("--config", type=Path, default=Path("configs/pogema_vq_prefix_min3_seed7.yaml"))
    parser.add_argument("--experiment", dest="experiment_name", default=None, help="configured experiment name (required when config contains several)")
    parser.add_argument("--maps", type=Path, default=None)
    parser.add_argument("--models-run", type=Path, default=Path("runs/pogema_vq_prefix_min3_mild35_seed7"))
    parser.add_argument("--output", type=Path, default=Path("runs/pogema_vq_prefix_mild35_benchmark"))
    parser.add_argument("--agents", default="8")
    parser.add_argument("--limit-maps", type=int, default=3)
    parser.add_argument("--map-offset", type=int, default=0)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--baselines", default="RHCR,LaCAM,Follower")
    args = parser.parse_args(argv)
    experiment_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.benchmark_root, args.experiment = pogema_paths(experiment_config, args.experiment_name)
    create_env_base, Environment, registry = _load_benchmark(args.benchmark_root)
    config = yaml.safe_load(args.experiment.read_text(encoding="utf-8"))
    maps_path = args.maps or args.experiment.parent / "maps.yaml"
    maps = yaml.safe_load(maps_path.read_text(encoding="utf-8"))
    registry.register_maps(maps)
    scenarios = list(config["scenarios"].items())[args.map_offset : args.map_offset + args.limit_maps]
    agent_counts = [int(value) for value in args.agents.split(",")]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = write_manifest(args, maps_path, args.output)
    all_rows = []
    for method in ("event_prefix",):
        algorithm = f"Token-{method}"
        rows = []
        for _, scenario in scenarios:
            for num_agents in agent_counts:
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
                    max_episode_steps=args.steps,
                    obs_radius=5,
                    observation_type="POMAPF",
                    collision_system="soft",
                    on_target="restart",
                    seed=int(scenario.get("seed", 0)),
                    with_animation=False,
                )
                env = wrap_global_guidance(create_env_base(env_config))
                controller = TokenLMAPFInference(TokenLMAPFConfig(
                    name="TokenLMAPF",
                    tokenizer_path=str(args.models_run / "models" / f"tokenizer_{method}.pt"),
                    policy_path=str(args.models_run / "models" / f"policy_{method}.pt"),
                    patch_radius=5,
                    device=args.device,
                ))
                metrics, _ = run_controller(env, controller, args.steps)
                row = {
                    "metrics": metrics,
                    "env_grid_search": {
                        "seed": int(scenario.get("seed", 0)),
                        "num_agents": num_agents,
                        "map_name": scenario["map_name"],
                    },
                    "algorithm": algorithm,
                }
                rows.append(row)
                all_rows.append(row)
        (args.output / f"{algorithm}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.output / "all_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    combined = write_comparison(all_rows, args.benchmark_root, args.experiment, [value.strip() for value in args.baselines.split(",") if value.strip()], args.output)
    print(json.dumps({"output": str(args.output), "runs": len(all_rows), "algorithms": sorted({row['algorithm'] for row in all_rows}), "comparison": str(args.output / 'comparison.csv'), "manifest": str(manifest)}, indent=2))


if __name__ == "__main__":
    main()
