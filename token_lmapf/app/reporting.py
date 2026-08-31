from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


def compact_training_summary(result: dict) -> dict:
    """Select the commonly reported metrics from tokenizer/policy training."""
    test = result.get("test", {}) if isinstance(result, dict) else {}
    return {
        key: test[key]
        for key in (
            "selection_loss", "latent_mse", "latent_cosine", "latent_norm",
            "action_accuracy", "exact_segment_accuracy",
            "first_action_accuracy", "endpoint_accuracy",
            "stop_bce", "stop_f1", "stop_balanced_accuracy",
            "predicted_mean_duration", "expert_mean_duration",
        )
        if key in test
    }


def compact_decoder_rl_summary(result: dict) -> dict:
    """Select the decoder-RL metrics shown in the command-line summary."""
    keys = (
        "decoder_loss",
        "decoder_reward_score", "decoder_goal_completion_rate",
        "decoder_progress", "decoder_invalid_static_rate",
        "decoder_dynamic_block_rate", "decoder_epochs",
        "decoder_latent_sample_std",
        "decoder_tick_consistency_mse", "decoder_segment_consistency_mse",
        "decoder_tick_consistency_reward", "decoder_segment_consistency_reward",
        "decoder_validation_tick_consistency_mse",
        "decoder_validation_segment_consistency_mse",
        "decoder_segments", "decoder_ppo_approx_kl",
        "decoder_ppo_clip_fraction", "decoder_ppo_updates",
        "decoder_mappo_actor_loss", "decoder_mappo_central_value_loss",
        "decoder_mappo_entropy",
        "policy_tokens", "policy_mean_duration",
    )
    return {key: result[key] for key in keys if key in result}


def _mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def _experiment_summary(config: dict) -> list[dict]:
    """Report the configured experiment/map collections without assuming one agent count."""
    summaries = []
    for index, experiment in enumerate(config.get("experiments", [])):
        if not isinstance(experiment, dict):
            continue
        grid_search = experiment.get("grid_search", {})
        summaries.append({
            "name": experiment.get("name", f"experiment-{index}"),
            "path": experiment.get("path"),
            "map_names": experiment.get("map_names"),
            "num_agents": grid_search.get("num_agents", []) if isinstance(grid_search, dict) else [],
        })
    return summaries


def write_report(run_dir: Path, config: dict) -> Path:
    """Write machine-readable experiment results; no Markdown report is produced."""
    metrics_dir = run_dir / "metrics"
    online = json.loads((metrics_dir / "online_summary.json").read_text(encoding="utf-8"))
    methods = ("event_prefix",)
    # ``evaluate --run-dir`` is intentionally usable with externally copied or
    # pre-trained checkpoints.  In that case online metrics exist but the
    # optional offline training reports do not; represent that truthfully
    # instead of making a completed evaluation fail while writing its JSON.
    def optional_test_metrics(prefix: str, method: str) -> dict | None:
        path = metrics_dir / f"{prefix}_{method}.json"
        return json.loads(path.read_text(encoding="utf-8")).get("test") if path.exists() else None

    tokenizers = {method: optional_test_metrics("tokenizer", method) for method in methods}
    policies = {method: optional_test_metrics("policy", method) for method in methods}
    with (metrics_dir / "online_episodes.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["controller"], row["map_type"])].append(row)
    online_by_map = [
        {
            "controller": controller,
            "map_type": map_type,
            "episodes": len(group),
            "throughput": _mean(group, "throughput"),
            "decision_reduction": _mean(group, "decision_reduction"),
            "policy_token_mean_length": _mean(group, "policy_token_mean_length"),
            "prefix_token_commits": _mean(group, "prefix_token_commits"),
            "prefix_token_mean_length": _mean(group, "prefix_token_mean_length"),
            "wait_step_ratio": _mean(group, "wait_step_ratio"),
            "environment_action_reverts": _mean(group, "environment_action_reverts"),
            "reservation_rejections": _mean(group, "reservation_rejections"),
            "pibt_resolutions": _mean(group, "pibt_resolutions"),
            "pibt_failures": _mean(group, "pibt_failures"),
            "pibt_runtime": _mean(group, "pibt_runtime"),
        }
        for (controller, map_type), group in sorted(grouped.items())
    ]

    data = config.get("data", {})
    report = {
        "schema_version": 1,
        "run_name": config.get("run_name"),
        "seed": config.get("seed"),
        "collection": {
            "algorithm": config.get("algorithm", {}),
            "experiments": _experiment_summary(config),
            "episodes_per_combination": {
                "train": data.get("train_episodes"),
                "val": data.get("val_episodes"),
                "test": data.get("test_episodes"),
            },
            "episode_steps": data.get("episode_steps"),
            "max_segment_len": data.get("max_segment_len"),
        },
        "tokenizer": tokenizers,
        "policy": policies,
        "online": online,
        "online_by_controller_and_map_type": online_by_map,
        "source_files": {
            "online_summary": "metrics/online_summary.json",
            "online_episodes": "metrics/online_episodes.csv",
            "online_native_episodes": "metrics/online_native_episodes.json",
        },
    }
    path = run_dir / "experiment_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
