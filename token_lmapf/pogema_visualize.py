from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import yaml
from pogema import AnimationConfig

from .pogema_benchmark import _load_benchmark, _map_size, run_controller, wrap_global_guidance, write_manifest
from .pogema_data import pogema_paths
from .pogema_integration import TokenLMAPFConfig, TokenLMAPFInference


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render Token-LMAPF trajectories with POGEMA AnimationMonitor")
    parser.add_argument("--config", type=Path, default=Path("configs/pogema_vq_prefix_min3_seed7.yaml"))
    parser.add_argument("--experiment", dest="experiment_name", default=None, help="configured experiment name (required when config contains several)")
    parser.add_argument("--models-run", type=Path, default=Path("runs/pogema_vq_prefix_min3_mild35_seed7"))
    parser.add_argument("--output", type=Path, default=Path("runs/pogema_vq_prefix_mild35_visualization"))
    parser.add_argument("--map-offset", type=int, default=36)
    parser.add_argument("--agents", type=int, default=8)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--length-bonus", type=float, default=0.15)
    args = parser.parse_args(argv)
    experiment_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.benchmark_root, args.experiment = pogema_paths(experiment_config, args.experiment_name)
    create_env_base, Environment, registry = _load_benchmark(args.benchmark_root)
    config = yaml.safe_load(args.experiment.read_text(encoding="utf-8"))
    maps_path = args.experiment.parent / "maps.yaml"
    maps = yaml.safe_load(maps_path.read_text(encoding="utf-8"))
    registry.register_maps(maps)
    _, scenario = list(config["scenarios"].items())[args.map_offset]
    starts = scenario["agents_xy"][: args.agents]
    target_streams = scenario["targets_xy"][: args.agents]
    targets = [stream[0] for stream in target_streams]
    possible_targets = sorted({tuple(position) for stream in target_streams for position in stream})
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = write_manifest(args, maps_path, args.output)
    results = []
    for method in ("event_prefix",):
        env_config = Environment(
            name="Environment",
            size=_map_size(maps[scenario["map_name"]]),
            map_name=scenario["map_name"],
            agents_xy=starts,
            targets_xy=targets,
            possible_targets_xy=possible_targets,
            num_agents=args.agents,
            max_episode_steps=args.steps,
            obs_radius=5,
            observation_type="POMAPF",
            collision_system="soft",
            on_target="restart",
            seed=int(scenario.get("seed", 0)),
            with_animation=True,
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
        animated = args.output / f"token-{method}.svg"
        static = args.output / f"token-{method}-static.svg"
        ego = args.output / f"token-{method}-ego0.svg"
        env.save_animation(str(animated), AnimationConfig(save_every_idx_episode=None))
        env.save_animation(str(static), AnimationConfig(static=True, save_every_idx_episode=None))
        env.save_animation(str(ego), AnimationConfig(egocentric_idx=0, save_every_idx_episode=None))
        results.append({"method": method, "map_name": scenario["map_name"], "metrics": metrics, "animation": animated.name, "static": static.name, "egocentric": ego.name})
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    cards = []
    for result in results:
        metric = result["metrics"]
        cards.append(
            f"<section><h2>Token-{html.escape(result['method'])}</h2>"
            f"<p>throughput={float(metric.get('avg_throughput', 0)):.4f}, fallback={float(metric.get('token_fallback_rate', 0)):.3f}, "
            f"avg token length={float(metric.get('token_avg_length', 0)):.3f}</p>"
            f"<object data='{html.escape(result['animation'])}' type='image/svg+xml'></object></section>"
        )
    page = "<!doctype html><meta charset='utf-8'><title>Token-LMAPF POGEMA visualization</title><style>body{font-family:system-ui;margin:2rem;background:#f6f7f9}section{background:white;padding:1rem;margin:1rem 0;border-radius:12px}object{width:min(720px,100%);height:720px}</style><h1>Token-LMAPF · POGEMA benchmark</h1>" + "".join(cards)
    (args.output / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps({"output": str(args.output), "map": scenario["map_name"], "results": results, "manifest": str(manifest)}, indent=2))


if __name__ == "__main__":
    main()
