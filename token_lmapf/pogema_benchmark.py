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
        for i in range(len(proposed)):
            for j in range(i + 1, len(proposed)):
                proposed_edge_swaps += int(proposed[i] == actual_positions[j] and proposed[j] == actual_positions[i] and actual_positions[i] != actual_positions[j])
        intended = list(actions)
        observations, rewards, terminated, truncated, info = env.step(actions)
        action_reverts += sum(before != after for before, after in zip(intended, actions))
        dones = [bool(a or b) for a, b in zip(terminated, truncated)]
        if hasattr(controller, "after_step"):
            controller.after_step(dones)
        completed_steps += 1
        if all(dones):
            break
    runtime = time.perf_counter() - start
    metrics = dict(info[0].get("metrics", {})) if isinstance(info, list) and info else {}
    metrics.setdefault("runtime", runtime)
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
    selected = {(row["env_grid_search"]["num_agents"], row["env_grid_search"]["map_name"]) for row in rows}
    category = experiment.parent.name
    combined = list(rows)
    for baseline in baselines:
        path = benchmark_root / "raw_data_LMAPF" / category / f"{baseline}.json"
        if not path.exists():
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        combined.extend(record for record in records if (record["env_grid_search"].get("num_agents"), record["env_grid_search"].get("map_name")) in selected)
    grouped: dict[str, list[dict]] = {}
    for row in combined:
        grouped.setdefault(row["algorithm"], []).append(row)
    summary = []
    for algorithm, group in sorted(grouped.items()):
        throughput = [float(row["metrics"].get("avg_throughput", 0.0)) for row in group]
        runtime = [float(row["metrics"].get("runtime", 0.0)) for row in group]
        throughput_mean, throughput_std, throughput_ci95 = _mean_std_ci(throughput)
        runtime_mean, runtime_std, runtime_ci95 = _mean_std_ci(runtime)
        summary.append({
            "algorithm": algorithm,
            "matched_runs": len(group),
            "avg_throughput": throughput_mean,
            "throughput_std": throughput_std,
            "throughput_ci95": throughput_ci95,
            "avg_runtime": runtime_mean,
            "runtime_std": runtime_std,
            "runtime_ci95": runtime_ci95,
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


def write_benchmark_report(
    token_rows: list[dict],
    comparison_rows: list[dict],
    models_run: Path,
    output: Path,
    steps: int,
    num_agents: list[int],
    experiment: Path,
) -> Path:
    comparison = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    by_algorithm = {row["algorithm"]: row for row in comparison}
    rhcr = by_algorithm.get("RHCR", {}).get("avg_throughput")
    lines = [
        "# Token-LMAPF POGEMA 实验报告",
        "",
        f"实验定义：`{experiment.as_posix()}`；每张地图 `{steps}` 步；智能体数量 `{', '.join(map(str, num_agents))}`。",
        "",
        "## 原始汇总表",
        "",
        "| 算法 | 匹配地图数 | 吞吐率 mean ± std | 95% CI 半宽 | 运行时间 mean ± std (s) | 相对 RHCR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison:
        relative = "—" if not rhcr else f"{(row['avg_throughput'] / rhcr - 1.0) * 100:+.1f}%"
        lines.append(
            f"| {row['algorithm']} | {row['matched_runs']} | {row['avg_throughput']:.4f} ± {row['throughput_std']:.4f} | "
            f"{row['throughput_ci95']:.4f} | {row['avg_runtime']:.3f} ± {row['runtime_std']:.3f} | {relative} |"
        )
    lines += ["", "## Token 逐地图原始数据", "", "| 方法 | 地图 | 吞吐率 | Token 决策 | 决策减少 | 平均 Token 长度 | 回退率 |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in token_rows:
        metric = row["metrics"]
        agents = int(row["env_grid_search"]["num_agents"])
        reduction = 1.0 - float(metric.get("token_decisions", steps * agents)) / max(steps * agents, 1)
        lines.append(
            f"| {row['algorithm']} | {row['env_grid_search']['map_name']} | {float(metric.get('avg_throughput', 0)):.4f} | "
            f"{int(metric.get('token_decisions', 0))} | {reduction:.2%} | {float(metric.get('token_avg_length', 0)):.3f} | "
            f"{float(metric.get('token_fallback_rate', 0)):.3f} |"
        )
    lines += ["", "## 静态地图条件 Token 证据", ""]
    for method in sorted({row["algorithm"].removeprefix("Token-") for row in token_rows}):
        metrics = _load_test_metrics(models_run, method)
        if not metrics:
            continue
        lines += [
            f"- `{method}`：动作 token 准确率 {metrics.get('token_accuracy', 0):.3f}，完整段重建率 {metrics.get('exact_reconstruction', 0):.3f}，"
            f"已观测静态障碍规避率 {metrics.get('static_obstacle_avoidance_rate', float('nan')):.3f}，整段留在观测窗且合法的比例 {metrics.get('static_path_valid_rate', float('nan')):.3f}，"
            f"语义纯度 {metrics.get('semantic_purity', 0):.3f}，"
            f"语义分类准确率 {metrics.get('semantic_accuracy', 0):.3f}，码本使用率 {metrics.get('codebook_usage', 0):.3f}。"
        ]
    event_profiles_path = models_run / "metrics" / "codebook_event.json"
    if event_profiles_path.exists():
        profiles = json.loads(event_profiles_path.read_text(encoding="utf-8"))
        dominant: dict[str, int] = {}
        used = 0
        for profile in profiles:
            if profile.get("count", 0) > 0:
                used += 1
                label = profile.get("dominant_semantic") or "unknown"
                dominant[label] = dominant.get(label, 0) + 1
        distribution = "，".join(f"{key}={value}" for key, value in sorted(dominant.items()))
        lines.append(f"- Event 码本使用 {used}/{len(profiles)} 个 code；主导语义 code 分布：{distribution}。")
    safety_keys = [
        "environment_action_reverts", "proposed_obstacle_hits", "proposed_vertex_conflicts", "proposed_edge_swaps",
        "token_static_rejections", "token_occupancy_rejections", "token_reservation_rejections", "token_wait_rejections", "token_shielded_agents",
    ]
    totals = {key: sum(float(row["metrics"].get(key, 0)) for row in token_rows) for key in safety_keys}
    lines += [
        "",
        "## 安全与冲突审计",
        "",
        f"- 向环境提交前的非法障碍/顶点冲突/边交换提案：{totals['proposed_obstacle_hits']:.0f} / {totals['proposed_vertex_conflicts']:.0f} / {totals['proposed_edge_swaps']:.0f}。",
        f"- 环境动作回退：{totals['environment_action_reverts']:.0f}；最终屏障改写智能体动作：{totals['token_shielded_agents']:.0f}。",
        f"- 候选过滤：静态地图 {totals['token_static_rejections']:.0f}，即时占用 {totals['token_occupancy_rejections']:.0f}，时空预约 {totals['token_reservation_rejections']:.0f}，纯等待 {totals['token_wait_rejections']:.0f}。",
        "",
        "## 结论与边界",
        "",
        "1. 多地图离线学习、静态地图条件编码、几何语义 code、异步执行和冲突屏障均已端到端跑通；零提交冲突必须与候选拒绝及屏障统计一起解读。",
        "2. 当前轻量 Token Policy 的吞吐率显著低于 RHCR/Follower，因而实验支持“表示与安全执行可行”，不支持“性能优于现有基线”。",
        "3. 统计量来自保留地图而非多随机种子；95% CI 是地图间近似区间。引用的基线来自仓库已有 raw_data，环境/Toolbox 版本及后续目标流并未做逐步同一性证明，属于参考对照而非严格公平复现。",
        "4. 下一步应优先加入距离场/专家蒸馏、增大多地图训练规模，并在同一锁定环境中重跑所有基线与多种子检验。",
        "",
    ]
    path = output / "experiment_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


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
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--length-bonus", type=float, default=0.15)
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
                    top_k=args.top_k,
                    length_bonus=args.length_bonus,
                    device=args.device,
                    parallel_backend="sequential",
                ))
                metrics, _ = run_controller(env, controller, args.steps)
                row = {"metrics": metrics, "env_grid_search": {"num_agents": num_agents, "map_name": scenario["map_name"]}, "algorithm": algorithm}
                rows.append(row)
                all_rows.append(row)
        (args.output / f"{algorithm}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.output / "all_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    combined = write_comparison(all_rows, args.benchmark_root, args.experiment, [value.strip() for value in args.baselines.split(",") if value.strip()], args.output)
    report = write_benchmark_report(all_rows, combined, args.models_run, args.output, args.steps, agent_counts, args.experiment)
    print(json.dumps({"output": str(args.output), "runs": len(all_rows), "algorithms": sorted({row['algorithm'] for row in all_rows}), "comparison": str(args.output / 'comparison.csv'), "report": str(report), "manifest": str(manifest)}, indent=2))


if __name__ == "__main__":
    main()
