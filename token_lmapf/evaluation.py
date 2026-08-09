from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm

from .data import read_jsonl
from .constants import action_from_positions
from .models import load_policy, load_tokenizer
from .simulation import AtomicGreedyController, LearnedTokenController, simulate_episode


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows])) if rows else 0.0


def _write_pogema_animations(run_dir: Path, traces: list[tuple[dict, str, list[dict]]], patch_radius: int) -> list[str]:
    """Replay evaluator actions through POGEMA's AnimationMonitor and save native SVGs."""
    from pogema import AnimationConfig, AnimationMonitor, GridConfig, pogema_v0

    output = run_dir / "visualizations"
    output.mkdir(parents=True, exist_ok=True)
    animation_radius = max(2, int(patch_radius))
    paths = []
    for episode, controller, trace in traces:
        if len(trace) < 2:
            continue
        safe_episode = str(episode["episode_id"]).replace("/", "_").replace("\\", "_")
        path = output / f"{controller}-{safe_episode}.svg"
        initial = trace[0]
        static_map = np.asarray(episode["static_map"], dtype=np.uint8)
        # Pydantic validates agents_xy before its map validator derives size.
        # Explicitly pass the true map extent so benchmark coordinates on maps
        # larger than POGEMA's default size cannot be rejected as out of bounds.
        map_size = int(max(static_map.shape))
        environment = AnimationMonitor(
            pogema_v0(grid_config=GridConfig(
                size=map_size,
                map=static_map.tolist(),
                agents_xy=initial["positions"],
                targets_xy=initial["goals"],
                num_agents=len(initial["positions"]),
                max_episode_steps=len(trace) - 1,
                obs_radius=animation_radius,
                observation_type="POMAPF",
                collision_system="soft",
                on_target="nothing",
            )),
            AnimationConfig(save_every_idx_episode=None),
        )
        environment.reset()
        for previous, current in zip(trace[:-1], trace[1:]):
            actions = [action_from_positions(tuple(start), tuple(end)) for start, end in zip(previous["positions"], current["positions"])]
            environment.step(actions)
            environment.unwrapped.grid.finishes_xy = [
                (int(goal[0]) + animation_radius, int(goal[1]) + animation_radius)
                for goal in current["goals"]
            ]
        environment.save_animation(str(path), AnimationConfig(save_every_idx_episode=None))
        paths.append(str(path.relative_to(run_dir)))
    return paths


def run_online_evaluation(run_dir: Path, config: dict, device: torch.device) -> dict:
    data_dir = run_dir / "data"
    episodes = read_jsonl(data_dir / "episodes_test.jsonl")[: int(config["evaluation"]["episodes"])]
    patch_radius = int(config["data"]["patch_radius"])
    top_k = int(config["evaluation"]["top_k"])
    controllers = [AtomicGreedyController()]
    method = "event_prefix"
    tokenizer = load_tokenizer(str(run_dir / "models" / f"tokenizer_{method}.pt"), device)
    policy = load_policy(str(run_dir / "models" / f"policy_{method}.pt"), device)
    controllers.append(LearnedTokenController(f"token_{method}", tokenizer, policy, patch_radius, top_k, device))
    animation = bool(config["evaluation"].get("animation", False))
    traces: list[tuple[dict, str, list[dict]]] = []
    rows = []
    for controller in controllers:
        for episode in tqdm(episodes, desc=f"Simulate {controller.name}", unit="episode", leave=False):
            trace: list[dict[str, list[list[int]]]] | None = [] if animation else None
            rows.append(simulate_episode(episode, controller, int(config["evaluation"]["steps"]), trace))
            if trace is not None:
                traces.append((episode, controller.name, trace))
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    with (metrics_dir / "online_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["controller"])].append(row)
    keys = ["throughput", "collisions", "decisions_per_agent_step", "decision_reduction", "fallback_rate", "mean_committed_length", "interruptions", "safety_interventions"]
    summary = {
        name: (
            {key: _mean(group, key) for key in keys}
            | {f"{key}_std": float(np.std([float(row[key]) for row in group])) for key in keys}
            | {"episodes": len(group)}
        )
        for name, group in grouped.items()
    }
    (metrics_dir / "online_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if animation:
        paths = _write_pogema_animations(run_dir, traces, patch_radius)
        (metrics_dir / "online_animations.json").write_text(json.dumps({"svgs": paths}, indent=2), encoding="utf-8")
    _plot_summary(summary, metrics_dir / "online_summary.png")
    return summary


def _plot_summary(summary: dict, path: Path) -> None:
    names = list(summary)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    panels = [("throughput", "Tasks / step"), ("decision_reduction", "Decision reduction"), ("fallback_rate", "Fallback rate")]
    for axis, (metric, title) in zip(axes, panels):
        axis.bar(names, [summary[name][metric] for name in names], color=["#777777", "#2878b5", "#9b59b6"][: len(names)])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
