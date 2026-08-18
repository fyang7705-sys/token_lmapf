from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from token_lmapf.ctde import (
    CentralizedIndividualCritic,
    DecisionTransition,
    _checkpoint_decision,
    _individual_tick_rewards,
    _logits_difference,
    _sample_stratified_roots,
    _validation_jobs,
    _variable_duration_gae,
)
from token_lmapf.evaluation import _held_out_splits, _native_jobs
from token_lmapf.grpo import RolloutStats


def _transition(value: float, reward: float, duration: int) -> DecisionTransition:
    scalar = torch.zeros(1)
    return DecisionTransition(
        scalar, scalar, scalar, scalar, scalar, 0, 0.0, value,
        scalar, torch.zeros(4), reward=reward, duration=duration,
    )


def test_centralized_context_is_permutation_invariant():
    torch.manual_seed(3)
    states = torch.randn(5, 8)
    active = torch.tensor([True, True, False, True, True])
    permutation = torch.tensor([3, 0, 4, 2, 1])
    first = CentralizedIndividualCritic.global_context(states, active)
    second = CentralizedIndividualCritic.global_context(
        states.index_select(0, permutation), active.index_select(0, permutation),
    )
    assert torch.allclose(first, second)


def test_individual_reward_does_not_read_other_agent_statistics():
    stats = RolloutStats(
        per_agent_completion=np.array([1.0, 0.0], dtype=np.float32),
        per_agent_progress=np.array([2.0, 1000.0], dtype=np.float32),
        per_agent_safety_intervention=np.array([0.0, 1000.0], dtype=np.float32),
        per_agent_stall=np.array([1.0, 1000.0], dtype=np.float32),
    )
    weights = {"completion": 8.0, "progress": 0.25, "safety_intervention": 3.0, "stall": 0.5}
    reward = _individual_tick_rewards(stats, weights)
    assert reward[0] == 8.0
    stats.per_agent_progress[1] = -9999
    stats.per_agent_safety_intervention[1] = -9999
    stats.per_agent_stall[1] = -9999
    assert _individual_tick_rewards(stats, weights)[0] == reward[0]


def test_variable_duration_gae_uses_only_same_agent_sequence():
    first = [_transition(1.0, 2.0, 2), _transition(3.0, 4.0, 1)]
    second = [_transition(100.0, -500.0, 3)]
    _variable_duration_gae([first, second], np.array([5.0, 7.0]), gamma=0.9, gae_lambda=0.8)
    last_delta = 4.0 + 0.9 * 5.0 - 3.0
    # Time-consistent semi-Markov trace: (gamma*lambda)^d over the option
    # span, not gamma^d * lambda (phase-1 spec).
    expected = 2.0 + 0.9**2 * 3.0 - 1.0 + (0.9 * 0.8) ** 2 * last_delta
    assert np.isclose(first[-1].advantage, last_delta)
    assert np.isclose(first[0].advantage, expected)
    before = [item.advantage for item in first]
    second[0].reward = 999999.0
    _variable_duration_gae([first, second], np.array([5.0, 7.0]), gamma=0.9, gae_lambda=0.8)
    assert np.allclose([item.advantage for item in first], before)


def test_critic_outputs_agent_specific_values():
    torch.manual_seed(5)
    critic = CentralizedIndividualCritic(8, 16)
    states = torch.randn(4, 8)
    values, contexts = critic.values(states, torch.ones(4, dtype=torch.bool))
    assert values.shape == (4,)
    assert contexts.shape == (4, 18)
    assert torch.equal(contexts[0], contexts[3])
    assert not torch.equal(values[0], values[3])


def test_stratified_root_sampling_covers_each_density():
    class World:
        def __init__(self, count):
            self.positions = [None] * count

    class Root:
        def __init__(self, count):
            self.world = World(count)

    roots = [Root(count) for count in (32, 32, 48, 48, 64, 64)]
    selected = _sample_stratified_roots(roots, [32, 48, 64], 4)
    counts = [len(root.world.positions) for root in selected]
    assert {32, 48, 64}.issubset(counts)


def test_held_out_splits_are_disjoint_and_contiguous():
    splits = _held_out_splits({"train_episodes": 20, "val_episodes": 18, "test_episodes": 18})
    assert splits == {"train": (0, 20), "val": (20, 18), "test": (38, 18)}
    train_start, train_count = splits["train"]
    val_start, val_count = splits["val"]
    test_start, test_count = splits["test"]
    assert val_start == train_start + train_count
    assert test_start == val_start + val_count
    with pytest.raises(ValueError):
        _held_out_splits({"train_episodes": -1})


def test_logits_difference_counts_disagreement_and_kl():
    torch.manual_seed(11)
    logits = torch.randn(6, 5)
    assert _logits_difference(logits, logits.clone()) == (0, 0.0)
    flipped = logits.clone()
    flipped[0] = -flipped[0]
    disagreements, kl = _logits_difference(logits, flipped)
    assert 1 <= disagreements <= 6
    assert kl >= 0.0
    with pytest.raises(ValueError):
        _logits_difference(torch.randn(2, 3), torch.randn(2, 4))


def test_checkpoint_decision_patience_logic():
    assert _checkpoint_decision(1.0, 1.5, 0, 4) == (True, 0, False)
    # A tie does not count as an improvement.
    assert _checkpoint_decision(1.5, 1.5, 0, 4) == (False, 1, False)
    assert _checkpoint_decision(1.5, 1.4, 3, 4) == (False, 4, True)
    # Improvement resets patience even late in training.
    assert _checkpoint_decision(1.5, 1.9, 3, 4) == (True, 0, False)
    with pytest.raises(ValueError):
        _checkpoint_decision(0.0, 1.0, 0, 0)


def test_validation_jobs_use_val_split_and_never_test_scenarios(monkeypatch):
    repo_root = Path(__file__).resolve().parent.parent
    config_path = repo_root / "configs" / "dynamic_dual_ctde_ablate_comp16.yaml"
    experiment = repo_root / "pogema-benchmark" / "algorithms" / "experiments" / "03-warehouse" / "03-warehouse-lmapf.yaml"
    if not (config_path.exists() and experiment.exists()):
        pytest.skip("benchmark experiment files not checked out")
    monkeypatch.chdir(repo_root)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    val_jobs = _validation_jobs(config)
    val_indices = [job[2] for job in val_jobs]
    # Val window is [train_episodes, train_episodes + val_episodes) = [20, 24),
    # repeated once per configured agent count.
    assert sorted(set(val_indices)) == [20, 21, 22, 23]
    assert {job[4] for job in val_jobs} == {32, 64, 128, 192}
    assert len(val_jobs) == 16
    test_jobs = list(_native_jobs(config))
    test_indices = {job[2] for job in test_jobs}
    # Checkpoint selection on the val window can never touch final test scenarios.
    assert set(val_indices).isdisjoint(test_indices)
