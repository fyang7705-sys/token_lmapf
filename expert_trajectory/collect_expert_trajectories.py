from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

# Allow execution as either module or script.
THIS_DIR = Path(__file__).resolve().parent
POGEMA_BENCHMARK_DIR = THIS_DIR.parent / "pogema-benchmark"
ALGORITHMS_DIR = POGEMA_BENCHMARK_DIR / "algorithms"
MAP_NAME = "05-puzzles"
if str(ALGORITHMS_DIR) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from action_utils import action_from_positions, to_xy
from segment import SegmentConfig, split_episode

XY = Tuple[int, int]


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_map_string(map_str: str) -> np.ndarray:
    lines = [line.rstrip("\n") for line in str(map_str).splitlines() if line.strip() != ""]
    if not lines:
        raise ValueError("empty map string")
    width = max(len(line) for line in lines)
    grid = np.ones((len(lines), width), dtype=np.uint8)
    for i, line in enumerate(lines):
        for j, ch in enumerate(line):
            grid[i, j] = 0 if ch in ".GSPT_0" else 1
    return grid


def iter_scenarios_from_config(exp_config: Dict, maps: Dict[str, str], limit: Optional[int] = None):
    env_cfg = exp_config.get("environment", {})
    scenarios = exp_config.get("scenarios") or {}
    yielded = 0

    # Prefer explicit benchmark scenarios because they include starts and target streams.
    for scenario_name, sc in scenarios.items():
        map_name = sc["map_name"]
        if map_name not in maps:
            continue
        agents_xy = [tuple(map(int, p)) for p in sc["agents_xy"]]
        raw_targets = sc.get("targets_xy")
        if raw_targets is None:
            targets_xy = [[tuple(map(int, p))] for p in sc.get("targets", [])]
        else:
            targets_xy = [[tuple(map(int, p)) for p in seq] for seq in raw_targets]
        num_agents = int(sc.get("num_agents", len(agents_xy)))
        max_steps = int(sc.get("max_episode_steps", env_cfg.get("max_episode_steps", 256)))
        seed = int(sc.get("seed", 0))
        yield {
            "scenario_name": scenario_name,
            "map_name": map_name,
            "static_map": parse_map_string(maps[map_name]),
            "agents_xy": agents_xy[:num_agents],
            "targets_xy": targets_xy[:num_agents],
            "num_agents": num_agents,
            "max_episode_steps": max_steps,
            "seed": seed,
            "on_target": env_cfg.get("on_target", "restart"),
        }
        yielded += 1
        if limit is not None and yielded >= limit:
            return


def build_env_for_scenario(sc: Dict):
    """Create pogema benchmark environment lazily.

    This function is intentionally isolated so the rest of the module can be
    imported on machines where benchmark dependencies are not installed.
    """
    from pogema import GridConfig
    from create_env import create_env_base

    cfg_kwargs = dict(
        map=sc["static_map"].tolist(),
        num_agents=sc["num_agents"],
        max_episode_steps=sc["max_episode_steps"],
        obs_radius=5,
        observation_type="POMAPF",
        collision_system="soft",
        on_target=sc.get("on_target", "restart"),
        seed=sc["seed"],
        with_animation=False,
    )
    if sc.get("agents_xy") is not None:
        cfg_kwargs["agents_xy"] = [list(p) for p in sc["agents_xy"]]
    if sc.get("targets_xy") is not None:
        # POGEMA accepts initial targets_xy. Lifelong future targets are handled
        # by possible_targets_xy or explicit benchmark wrappers when available.
        cfg_kwargs["targets_xy"] = [list(seq[0]) for seq in sc["targets_xy"]]
        cfg_kwargs["possible_targets_xy"] = sorted({tuple(p) for seq in sc["targets_xy"] for p in seq})
    config = GridConfig(**cfg_kwargs)
    # pogema-benchmark/create_env.py expects this benchmark-only flag on the
    # config object, while some installed POGEMA GridConfig versions do not
    # define it as a field. Attach it after construction for compatibility.
    if not hasattr(config, "with_animation"):
        object.__setattr__(config, "with_animation", False)
    return create_env_base(config)


def make_expert(name: str):
    name = name.lower()
    if name == "rhcr":
        from rhcr_cpp.rhcr import RHCRConfig, RHCRInference
        return RHCRInference(RHCRConfig(name="RHCR", simulation_window=5, planning_window=10, time_limit=10, low_level_planner="SIPP", solver="PBS"))
    if name == "lacam":
        from lacam.inference import LacamInference, LacamInferenceConfig
        return LacamInference(LacamInferenceConfig(name="LaCAM"))
    raise ValueError(f"Unsupported expert {name!r}. Use RHCR first; LaCAM needs compiled liblacam.")


def collect_with_env(sc: Dict, expert_name: str) -> Dict:
    env = build_env_for_scenario(sc)
    expert = make_expert(expert_name)
    observations, infos = env.reset()
    n = len(observations)
    positions: List[List[XY]] = [[to_xy(obs["global_xy"])] for obs in observations]
    targets: List[List[XY]] = [[to_xy(obs.get("global_target_xy", obs.get("target_xy", positions[i][0])))] for i, obs in enumerate(observations)]
    actions_by_agent: List[List[int]] = [[] for _ in range(n)]
    rewards = dones = None
    info = None

    for step in range(sc["max_episode_steps"]):
        actions = expert.act(observations, rewards, dones, info)
        actions = [int(a) for a in actions]
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        dones = [bool(t or tr) for t, tr in zip(terminated, truncated)] if isinstance(terminated, (list, tuple)) else terminated
        for i, obs in enumerate(next_obs):
            new_pos = to_xy(obs["global_xy"])
            positions[i].append(new_pos)
            actions_by_agent[i].append(action_from_positions(positions[i][-2], new_pos))
            targets[i].append(to_xy(obs.get("global_target_xy", targets[i][-1])))
        observations = next_obs
        if all(dones) if isinstance(dones, (list, tuple)) else bool(dones):
            break

    return {
        "episode_id": f"{sc['scenario_name']}-{expert_name}-{int(time.time() * 1000)}",
        "scenario_name": sc["scenario_name"],
        "map_name": sc["map_name"],
        "expert": expert_name,
        "seed": sc["seed"],
        "max_episode_steps": sc["max_episode_steps"],
        "static_map": sc["static_map"].astype(np.uint8).tolist(),
        "agents": [
            {
                "agent_id": i,
                "positions": [list(p) for p in positions[i]],
                "actions": actions_by_agent[i],
                "targets": [list(t) for t in targets[i]],
            }
            for i in range(n)
        ],
    }


def write_json(path: Path, records: Iterable[Dict]):
    """Write records as one standard JSON array file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(list(records), f, ensure_ascii=False, indent=2, default=json_default)
        f.write("\n")


def main(argv=None):
    time_stamp = datetime.fromtimestamp(time.time(), tz=timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description="Collect expert trajectories and split ConditionalAutoencoder action segments for Token_LMAPF.")
    parser.add_argument("--experiment", type=Path, default=ALGORITHMS_DIR / "experiments" / MAP_NAME / f"{MAP_NAME}-lmapf.yaml")
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "outputs" / f"{MAP_NAME}-{time_stamp}")
    parser.add_argument("--expert", default="RHCR", choices=["RHCR", "LaCAM"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-len", type=int, default=8)
    parser.add_argument("--patch-radius", type=int, default=5)
    parser.add_argument("--no-patches", action="store_true", help="omit local_static_patch arrays from JSON output for smaller debug files")
    args = parser.parse_args(argv)

    maps_path = args.experiment.parent / "maps.yaml"
    exp_config = load_yaml(args.experiment)
    maps = load_yaml(maps_path)
    seg_cfg = SegmentConfig(max_len=args.max_len, patch_radius=args.patch_radius)

    raw_records = []
    segmented_records = []
    for sc in iter_scenarios_from_config(exp_config, maps, args.limit):
        ep = collect_with_env(sc, args.expert)
        raw_records.append(ep)
        segmented_records.append(split_episode(ep, cfg=seg_cfg, include_patches=not args.no_patches))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "expert_trajectories.json", raw_records)
    write_json(args.out_dir / "expert_segments.json", segmented_records)
    num_segments = sum(len(agent["segments"]) for ep in segmented_records for agent in ep["agents"])
    num_actions = sum(len(agent["actions"]) for ep in segmented_records for agent in ep["agents"])
    map_names = sorted({ep["map_name"] for ep in segmented_records})
    scenario_names = [ep["scenario_name"] for ep in segmented_records]
    meta = {
        "timestamp": time_stamp,
        "experiment": str(args.experiment),
        "maps_yaml": str(maps_path),
        "map_name": MAP_NAME,
        "collected_map_names": map_names,
        "scenario_names": scenario_names,
        "expert": args.expert,
        "limit": args.limit,
        "segment_config": seg_cfg.__dict__,
        "include_patches": not args.no_patches,
        "num_episodes": len(segmented_records),
        "num_actions": num_actions,
        "num_segments": num_segments,
        "avg_segment_length": (num_actions / num_segments) if num_segments else 0.0,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"out_dir": str(args.out_dir), "episodes": len(segmented_records), "num_actions": num_actions, "num_segments": num_segments, "timestamp": time_stamp}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


