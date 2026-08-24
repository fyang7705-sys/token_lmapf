import json
from pathlib import Path

from token_lmapf.evaluation import _native_jobs
from token_lmapf.pogema_benchmark import write_comparison


def test_comparison_matches_official_baselines_by_seed_and_agent_count(tmp_path: Path):
    benchmark = tmp_path / "benchmark"
    category = benchmark / "raw_data_LMAPF" / "03-warehouse"
    category.mkdir(parents=True)
    baseline = [{
        "algorithm": "Follower",
        "env_grid_search": {"seed": 38, "num_agents": 64},
        "metrics": {"avg_throughput": 3.0, "runtime": 2.0},
    }]
    (category / "Follower.json").write_text(json.dumps(baseline), encoding="utf-8")
    experiment = tmp_path / "03-warehouse" / "experiment.yaml"
    experiment.parent.mkdir(parents=True)
    rows = [{
        "algorithm": "Token-event_prefix",
        "env_grid_search": {"seed": 38, "num_agents": 64, "map_name": "wfi_warehouse"},
        "metrics": {"avg_throughput": 3.1, "runtime": 1.5},
    }]
    output = tmp_path / "output"
    output.mkdir()

    combined = write_comparison(rows, benchmark, experiment, ["Follower"], output)

    assert {row["algorithm"] for row in combined} == {"Follower", "Token-event_prefix"}
    summary = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert {row["algorithm"]: row["matched_runs"] for row in summary} == {
        "Follower": 1, "Token-event_prefix": 1,
    }


def test_native_jobs_selects_validation_without_test_overlap(tmp_path: Path, monkeypatch):
    experiment = tmp_path / "experiment.yaml"
    maps = tmp_path / "maps.yaml"
    scenarios = {
        str(index): {"map_name": "grid", "agents_xy": [], "targets_xy": []}
        for index in range(12)
    }
    experiment.write_text(json.dumps({"scenarios": scenarios}), encoding="utf-8")
    maps.write_text(json.dumps({"grid": {}}), encoding="utf-8")
    monkeypatch.setattr(
        "token_lmapf.pogema_data.collection_experiments",
        lambda config: [{
            "name": "fixture", "path": experiment, "map_names": None,
            "scenario_offset": 0, "num_agents": [32, 128],
        }],
    )
    config = {
        "data": {"train_episodes": 4, "val_episodes": 3, "test_episodes": 2},
        "evaluation": {"episodes": 2},
    }

    validation = list(_native_jobs(config, split="val", count=3, agent_counts=[32]))
    test = list(_native_jobs(config))

    assert {job[2] for job in validation} == {7, 8, 9}
    assert {job[2] for job in test} == {10, 11}
    assert {job[2] for job in validation}.isdisjoint({job[2] for job in test})
    assert {job[4] for job in validation} == {32}
