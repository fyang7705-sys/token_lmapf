from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import as_completed
from dataclasses import asdict, fields
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

from ..data.npz_conversion import convert_data_dir, convert_persistent_policy_data_dir

from ..core.constants import action_from_positions
from ..core.parallel import create_process_pool
from ..data.data import DataConfig, iter_jsonl, read_jsonl, segment_episode, segment_event_prefixes, write_jsonl


# One RHCR wrapper per worker. Reconstructing the native PogemaAgent for every
# submitted episode can leave stale C++ state behind in long-lived workers.
_WORKER_EXPERT = None
_WORKER_EXPERT_KEY = None


def parse_map(text: str) -> np.ndarray:
    """Parse benchmark map text with POGEMA's own symbol semantics.

    POGEMA benchmark maps use more than ``.`` and ``#``: warehouse maps use
    ``!``, ``@`` and ``$`` as traversable cells with sampling annotations.
    Reimplementing this mapping caused the whole warehouse map to be encoded
    as obstacles.  Delegate to GridConfig so offline features and the native
    environment always share one definition of traversability.
    """
    from pogema import GridConfig

    obstacles, *_ = GridConfig.str_map_to_list(text, free=0, obstacle=1)
    return np.asarray(obstacles, dtype=np.uint8)


def collection_experiments(config: dict) -> list[dict]:
    """Validate collection experiments and expand their agent-count grid."""
    raw_experiments = config.get("experiments")
    if not isinstance(raw_experiments, list) or not raw_experiments:
        raise ValueError("experiments must be a non-empty list")
    names: set[str] = set()
    experiments: list[dict] = []
    for index, raw in enumerate(raw_experiments):
        if not isinstance(raw, dict):
            raise ValueError(f"experiments[{index}] must be a mapping")
        name = str(raw.get("name", f"experiment-{index}"))
        if name in names:
            raise ValueError(f"experiment names must be unique; duplicate {name!r}")
        path = raw.get("path")
        if not path:
            raise ValueError(f"experiments[{index}].path must point to a POGEMA experiment YAML")
        grid_search = raw.get("grid_search", {})
        agent_counts = grid_search.get("num_agents") if isinstance(grid_search, dict) else None
        if not isinstance(agent_counts, list) or not agent_counts:
            raise ValueError(f"experiments[{index}].grid_search.num_agents must be a non-empty list")
        agent_counts = [int(value) for value in agent_counts]
        if any(value < 1 for value in agent_counts) or len(set(agent_counts)) != len(agent_counts):
            raise ValueError(f"experiments[{index}].grid_search.num_agents must contain unique positive integers")
        map_names = raw.get("map_names")
        if map_names is not None and (not isinstance(map_names, list) or not map_names):
            raise ValueError(f"experiments[{index}].map_names must be a non-empty list when provided")
        names.add(name)
        experiments.append({
            "name": name,
            "path": Path(path),
            "num_agents": agent_counts,
            "map_names": None if map_names is None else {str(map_name) for map_name in map_names},
            "scenario_offset": int(raw.get("scenario_offset", 0)),
        })
    return experiments


def pogema_paths(config: dict, experiment_name: str | None = None) -> tuple[Path, Path]:
    """Resolve benchmark root and one configured experiment for evaluation tools."""
    benchmark_root = Path(config.get("pogema", {}).get("benchmark_root", "pogema-benchmark"))
    experiments = collection_experiments(config)
    if experiment_name is None:
        if len(experiments) != 1:
            raise ValueError("multiple experiments configured; select one by name")
        selected = experiments[0]
    else:
        selected = next((item for item in experiments if item["name"] == experiment_name), None)
        if selected is None:
            raise ValueError(f"unknown experiment {experiment_name!r}")
    return benchmark_root, selected["path"]


def _load_expert_types(config: dict):
    algorithm_config = config.get("algorithm")
    if not isinstance(algorithm_config, dict) or "name" not in algorithm_config:
        raise ValueError("algorithm.name must select the expert trajectory generator")
    expert_name = str(algorithm_config["name"]).upper()
    if expert_name != "RHCR":
        raise ValueError(f"unsupported configured expert {expert_name!r}; only RHCR is enabled")
    # RHCR is compiled by cppimport. Conda's Boost package is header-only for
    # this code path, so make its include directory visible to the MSVC build.
    boost_include = Path(sys.prefix) / "Library" / "include"
    if (boost_include / "boost").exists():
        current_include = os.environ.get("INCLUDE", "")
        os.environ["INCLUDE"] = str(boost_include) + (os.pathsep + current_include if current_include else "")

    from rhcr_cpp.rhcr import RHCRConfig, RHCRInference

    rhcr_options = dict(algorithm_config.get("rhcr", {}))
    return expert_name, RHCRConfig, RHCRInference, rhcr_options


def build_expert(config: dict):
    """Build the benchmark RHCR implementation registered by algorithms/eval.py."""
    expert_name, RHCRConfig, RHCRInference, rhcr_options = _load_expert_types(config)
    return expert_name, RHCRInference(RHCRConfig(name="RHCR", **rhcr_options))


def _world_positions(env, radius: int) -> list[tuple[int, int]]:
    return [tuple(int(value - radius) for value in position) for position in env.unwrapped.grid.get_agents_xy()]


def _world_targets(env, radius: int) -> list[tuple[int, int]]:
    return [tuple(int(value - radius) for value in target) for target in env.unwrapped.grid.get_targets_xy()]


def _done_flags(terminated, truncated, count: int) -> list[bool]:
    if isinstance(terminated, (list, tuple, np.ndarray)):
        return [bool(term or trunc) for term, trunc in zip(terminated, truncated)]
    return [bool(terminated or truncated)] * count


def _scripted_global_targets(streams: list[list[list[int]]], radius: int) -> list[list[tuple[int, int]]]:
    """Convert scenario target queues to POGEMA's bordered global coordinates."""
    return [[(int(row) + radius, int(col) + radius) for row, col in stream] for stream in streams]


def collection_options(config: dict) -> tuple[int, bool]:
    raw = config.get("collection", {})
    if not isinstance(raw, dict):
        raise ValueError("collection must be a mapping")
    workers = int(raw.get("workers", 1))
    if workers < 1:
        raise ValueError("collection.workers must be at least 1")
    return workers, bool(raw.get("progress", True))


def _register_maps_once(registry, maps: dict) -> None:
    """Register only unseen maps in a long-lived worker process."""
    registered = registry.get_maps()
    conflicting = [name for name, grid in maps.items() if name in registered and registered[name] != grid]
    if conflicting:
        raise ValueError(f"map names already registered with different contents: {sorted(conflicting)}")
    unseen = {name: grid for name, grid in maps.items() if name not in registered}
    if unseen:
        registry.register_maps(unseen)


def _validate_scenario_positions(grid: np.ndarray, scenario: dict, num_agents: int) -> None:
    """Fail fast if offline map features disagree with POGEMA scenario coordinates."""
    checks = []
    for agent, start in enumerate(scenario["agents_xy"][:num_agents]):
        checks.append((f"agent {agent} start", start))
    for agent, stream in enumerate(scenario["targets_xy"][:num_agents]):
        checks.append((f"agent {agent} initial target", stream[0]))
    for label, raw in checks:
        position = tuple(int(value) for value in raw)
        if not (0 <= position[0] < grid.shape[0] and 0 <= position[1] < grid.shape[1]) or int(grid[position]) != 0:
            raise ValueError(
                f"POGEMA-parsed static map marks {label} at {position} as blocked; "
                "check map parsing and benchmark map registration"
            )


def collect_episode(
    create_env_base,
    Environment,
    maps: dict,
    scenario: dict,
    cfg: DataConfig,
    split: str,
    index: int,
    expert,
    experiment_name: str = "pogema",
) -> dict:
    grid = parse_map(maps[scenario["map_name"]])
    _validate_scenario_positions(grid, scenario, cfg.num_agents)
    streams = scenario["targets_xy"][: cfg.num_agents]
    env_config = Environment(
        name="Environment",
        size=max(grid.shape),
        map_name=scenario["map_name"],
        agents_xy=scenario["agents_xy"][: cfg.num_agents],
        targets_xy=[stream[0] for stream in streams],
        num_agents=cfg.num_agents,
        max_episode_steps=cfg.episode_steps,
        obs_radius=cfg.patch_radius,
        observation_type="POMAPF",
        collision_system="soft",
        on_target="restart",
        seed=int(scenario.get("seed", cfg.seed + index)),
        with_animation=False,
    )
    env = create_env_base(env_config)
    observations, _ = env.reset()
    radius = cfg.patch_radius
    scripted_targets = _scripted_global_targets(streams, radius)
    for agent, observation in enumerate(observations):
        observation["global_lifelong_targets_xy"] = scripted_targets[agent]
    target_indices = [0] * cfg.num_agents
    positions = _world_positions(env, radius)
    histories = [[position] for position in positions]
    goals = _world_targets(env, radius)
    targets = [[goal] for goal in goals]
    completed = [0] * cfg.num_agents
    rewards = dones = infos = None
    for _ in range(cfg.episode_steps):
        proposed_actions = [int(action) for action in expert.act(observations, rewards, dones, infos)]
        if len(proposed_actions) != cfg.num_agents:
            raise ValueError(f"RHCR returned {len(proposed_actions)} actions for {cfg.num_agents} agents")
        next_observations, rewards, terminated, truncated, infos = env.step(proposed_actions)
        dones = _done_flags(terminated, truncated, cfg.num_agents)
        expert.after_step(dones)
        # POGEMA's generic restart policy samples a common target pool. That
        # can cross connected components on benchmark maps. Restore the
        # agent-specific, prevalidated target stream declared by the scenario.
        grid_state = env.unwrapped.grid
        for agent, reward in enumerate(rewards):
            if reward <= 0 or target_indices[agent] + 1 >= len(scripted_targets[agent]):
                continue
            target_indices[agent] += 1
            next_target = scripted_targets[agent][target_indices[agent]]
            if hasattr(grid_state, "finishes_xy"):
                grid_state.finishes_xy[agent] = next_target
            if agent < len(next_observations):
                next_observations[agent]["global_target_xy"] = next_target
        positions = _world_positions(env, radius)
        goals = _world_targets(env, radius)
        for agent in range(cfg.num_agents):
            histories[agent].append(positions[agent])
            targets[agent].append(goals[agent])
            completed[agent] += int(rewards[agent] > 0)
        observations = next_observations
        if all(dones):
            break
    agents = []
    for agent in range(cfg.num_agents):
        actions = [action_from_positions(src, dst) for src, dst in zip(histories[agent][:-1], histories[agent][1:])]
        agents.append({
            "agent_id": agent,
            "positions": [list(position) for position in histories[agent]],
            "actions": actions,
            "targets": [list(target) for target in targets[agent]],
            "tasks_completed": completed[agent],
        })
    return {
        "episode_id": f"pogema-{experiment_name}-{split}-{index:03d}-a{cfg.num_agents}-{scenario['map_name']}",
        "split": split,
        "experiment": experiment_name,
        "num_agents": cfg.num_agents,
        "map_type": "pogema",
        "expert": "RHCR",
        "static_map": grid.tolist(),
        "agents": agents,
    }


def _collect_worker(payload: dict) -> tuple[str, int, dict]:
    """Process-safe worker: each rollout owns its POGEMA environment and RHCR state."""
    algorithms = Path(payload["benchmark_root"]) / "algorithms"
    if str(algorithms) not in sys.path:
        sys.path.insert(0, str(algorithms))
    from create_env import create_env_base
    from pogema_toolbox.create_env import Environment
    from pogema_toolbox.registry import ToolboxRegistry

    global _WORKER_EXPERT, _WORKER_EXPERT_KEY
    _register_maps_once(ToolboxRegistry, payload["maps"])
    algorithm = payload["algorithm"]
    key = repr(sorted(algorithm.items())) if isinstance(algorithm, dict) else repr(algorithm)
    if _WORKER_EXPERT is None or _WORKER_EXPERT_KEY != key:
        _, _WORKER_EXPERT = build_expert({"algorithm": algorithm})
        _WORKER_EXPERT_KEY = key
    expert = _WORKER_EXPERT
    if hasattr(expert, "reset_states"):
        expert.reset_states()
    episode = collect_episode(
        create_env_base,
        Environment,
        payload["maps"],
        payload["scenario"],
        payload["cfg"],
        payload["split"],
        payload["index"],
        expert,
        payload["experiment_name"],
    )
    return payload["split"], payload["order"], episode


def _segment_worker(payload: dict) -> list[dict]:
    """Process-safe worker: segment one episode with the requested method."""
    return payload["segmenter"](payload["episode"], payload["cfg"])


def _segment_records(
    episodes_path: Path,
    segmenter,
    cfg: DataConfig,
    workers: int,
    progress,
    segment_count: list[int],
) -> Iterable[dict]:
    """Yield segments in deterministic order, optionally parallelized.

    Segmentation is pure numpy on a single episode, so it can run in worker
    processes with the same worker pool as RHCR rollout collection.  A bounded
    in-flight window keeps prefix expansion from materializing the whole
    dataset in RAM while preserving output order.
    """
    if workers <= 1:
        for episode in iter_jsonl(episodes_path):
            samples = segmenter(episode, cfg)
            segment_count[0] += len(samples)
            yield from samples
            if progress is not None:
                progress.update(1)
        return
    window = max(1, workers * 2)
    with create_process_pool(workers) as executor:
        batch: list[dict] = []
        for episode in iter_jsonl(episodes_path):
            batch.append(episode)
            if len(batch) >= window:
                futures = [
                    executor.submit(_segment_worker, {"episode": item, "cfg": cfg, "segmenter": segmenter})
                    for item in batch
                ]
                for future in futures:
                    samples = future.result()
                    segment_count[0] += len(samples)
                    yield from samples
                    if progress is not None:
                        progress.update(1)
                batch = []
        if batch:
            futures = [
                executor.submit(_segment_worker, {"episode": item, "cfg": cfg, "segmenter": segmenter})
                for item in batch
            ]
            for future in futures:
                samples = future.result()
                segment_count[0] += len(samples)
                yield from samples
                if progress is not None:
                    progress.update(1)


def generate_pogema_dataset(
    config: dict,
    output: Path,
    reuse_episodes: bool = False,
) -> dict:
    benchmark_root = Path(config.get("pogema", {}).get("benchmark_root", "pogema-benchmark"))
    experiments = collection_experiments(config)
    algorithms = benchmark_root / "algorithms"
    if str(algorithms) not in sys.path:
        sys.path.insert(0, str(algorithms))
    allowed_data_fields = {field.name for field in fields(DataConfig)}
    data_raw = {
        key: value
        for key, value in config["data"].items()
        if key in allowed_data_fields and key != "num_agents"
    }
    base_cfg = DataConfig(seed=int(config["seed"]), **data_raw)
    workers, show_progress = collection_options(config)
    # Import once so cppimport completes before Windows workers start, without
    # leaving a native controller instance alive in the parent process.
    expert_name, _, _, _ = _load_expert_types(config)
    counts = {
        "train": base_cfg.train_episodes,
        "val": base_cfg.val_episodes,
        "test": base_cfg.test_episodes,
    }
    metadata_counts = {}
    output.mkdir(parents=True, exist_ok=True)
    expected_per_split = sum(len(item["num_agents"]) for item in experiments)
    episodes_by_split: dict[str, list[dict]] = {split: [] for split in counts}
    episode_paths = {split: output / f"episodes_{split}.jsonl" for split in counts}
    existing = {split: path.exists() for split, path in episode_paths.items()}
    if reuse_episodes and any(existing.values()) and not all(existing.values()):
        raise ValueError("only part of the episode splits exists; recollect without --reuse-episodes")
    if reuse_episodes and all(existing.values()):
        for split, count in counts.items():
            episodes = read_jsonl(episode_paths[split])
            expected = count * expected_per_split
            if len(episodes) != expected:
                raise ValueError(f"existing {split} episode count is {len(episodes)}, expected {expected}")
            if any(episode.get("expert") != expert_name for episode in episodes):
                raise ValueError(
                    f"existing {split} episodes were not collected with {expert_name}; "
                    "recollect without --reuse-episodes"
                )
            episodes_by_split[split] = episodes
    else:
        jobs: list[dict] = []
        order_by_split = {split: 0 for split in counts}
        required_scenarios = sum(int(count) for count in counts.values())
        for experiment_index, experiment_spec in enumerate(experiments):
            experiment_path = experiment_spec["path"]
            raw = yaml.safe_load(experiment_path.read_text(encoding="utf-8"))
            maps = yaml.safe_load((experiment_path.parent / "maps.yaml").read_text(encoding="utf-8"))
            scenarios = list(raw["scenarios"].values())
            if experiment_spec["map_names"] is not None:
                unknown_maps = experiment_spec["map_names"] - set(maps)
                if unknown_maps:
                    raise ValueError(f"{experiment_spec['name']} references unknown maps: {sorted(unknown_maps)}")
                scenarios = [item for item in scenarios if item["map_name"] in experiment_spec["map_names"]]
            offset = int(experiment_spec["scenario_offset"])
            scenario_pool = scenarios[offset:]
            if len(scenario_pool) < required_scenarios:
                raise ValueError(
                    f"not enough {experiment_spec['name']} scenarios for disjoint splits: "
                    f"requested {required_scenarios} after offset {offset}, found {len(scenario_pool)}"
                )
            if bool(base_cfg.shuffle_splits):
                rng = np.random.default_rng(int(base_cfg.seed) + experiment_index * 1_000_003)
                permutation = rng.permutation(len(scenario_pool))[:required_scenarios]
                split_pool = [scenario_pool[int(index)] for index in permutation]
            else:
                split_pool = scenario_pool[:required_scenarios]
            for num_agents in experiment_spec["num_agents"]:
                if any(len(item["agents_xy"]) < num_agents or len(item["targets_xy"]) < num_agents for item in split_pool):
                    raise ValueError(f"{experiment_spec['name']} has a scenario without {num_agents} agents and target streams")
                cfg = DataConfig(**{**asdict(base_cfg), "num_agents": num_agents})
                cursor = 0
                for split, count in counts.items():
                    chosen = split_pool[cursor : cursor + count]
                    for index, scenario in enumerate(chosen):
                        map_name = scenario["map_name"]
                        jobs.append({
                            "benchmark_root": str(benchmark_root),
                            "algorithm": config["algorithm"],
                            "maps": {map_name: maps[map_name]},
                            "scenario": scenario,
                            "cfg": cfg,
                            "split": split,
                            "index": offset + cursor + index,
                            "experiment_name": experiment_spec["name"],
                            "order": order_by_split[split],
                        })
                        order_by_split[split] += 1
                    cursor += count

        collected = {split: {} for split in counts}
        progress = None
        if show_progress:
            from tqdm.auto import tqdm

            progress = tqdm(total=len(jobs), desc="Collect RHCR trajectories", unit="episode", dynamic_ncols=True)
        try:
            if workers == 1:
                results = map(_collect_worker, jobs)
                for split, order, episode in results:
                    collected[split][order] = episode
                    if progress is not None:
                        progress.update(1)
            else:
                # RHCR is a native C++ extension; fork can corrupt its state
                # and crash the parent while the pool is being torn down.
                with create_process_pool(workers) as executor:
                    futures = {executor.submit(_collect_worker, job): job for job in jobs}
                    for future in as_completed(futures):
                        job = futures[future]
                        try:
                            split, order, episode = future.result()
                        except Exception as error:
                            raise RuntimeError(
                                f"RHCR collection failed for {job['experiment_name']} / {job['split']} / "
                                f"{job['scenario']['map_name']} / {job['cfg'].num_agents} agents"
                            ) from error
                        collected[split][order] = episode
                        if progress is not None:
                            progress.update(1)
        finally:
            if progress is not None:
                progress.close()
        episodes_by_split = {
            split: [episode for _, episode in sorted(collected[split].items())]
            for split in counts
        }

    for split, episodes in episodes_by_split.items():
        write_jsonl(episode_paths[split], episodes)
    # Rollout episodes can be large as well.  Once their JSONL files are durable,
    # the following pass reads them back one at a time, so retaining these lists
    # would defeat the streaming segmentation below.
    episodes_by_split.clear()
    # Segment from JSONL streams rather than materializing every prefix in RAM.
    # Prefix expansion is much larger than the rollout collection itself.
    for split, count in counts.items():
        episodes_path = episode_paths[split]
        total_episodes = count * expected_per_split
        for method, segmenter in (("event", segment_episode), ("event_prefix", segment_event_prefixes)):
            segment_count = [0]
            progress = None
            if show_progress:
                from tqdm.auto import tqdm

                progress = tqdm(
                    total=total_episodes,
                    desc=f"Segment {method} ({split})",
                    unit="episode",
                    dynamic_ncols=True,
                )
            try:
                records = _segment_records(episodes_path, segmenter, base_cfg, workers, progress, segment_count)
                write_jsonl(output / f"segments_{method}_{split}.jsonl", records)
            finally:
                if progress is not None:
                    progress.close()
            metadata_counts[f"{method}_{split}"] = segment_count[0]
    convert_data_dir(output, int(base_cfg.max_segment_len))
    convert_persistent_policy_data_dir(
        output,
        int(base_cfg.max_segment_len),
        workers=min(max(workers, 1), 4),
        progress=show_progress,
    )
    metadata_config = asdict(base_cfg)
    metadata_config.pop("num_agents", None)
    metadata = {
        "backend": "pogema-benchmark",
        "map_parser": "pogema.GridConfig.str_map_to_list",
        "algorithm": expert_name,
        "collection": {"workers": workers, "progress": show_progress},
        "split_strategy": {
            "kind": "seeded_disjoint_scenarios",
            "shuffle": bool(base_cfg.shuffle_splits),
            "seed": int(base_cfg.seed),
            "episodes_per_density": counts,
        },
        "experiments": [
            {"name": item["name"], "path": str(item["path"]), "num_agents": item["num_agents"], "map_names": None if item["map_names"] is None else sorted(item["map_names"])}
            for item in experiments
        ],
        "config": metadata_config,
        "counts": metadata_counts,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect RHCR expert trajectories inside POGEMA benchmark scenarios")
    parser.add_argument("--config", type=Path, default=Path("configs/pogema_validation.yaml"))
    parser.add_argument("--reuse-episodes", action="store_true", help="keep existing POGEMA rollouts and only rebuild segments")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = Path(config.get("output_root", "runs")) / config["run_name"] / "data"
    print(json.dumps(generate_pogema_dataset(config, output, args.reuse_episodes), indent=2))


if __name__ == "__main__":
    main()
