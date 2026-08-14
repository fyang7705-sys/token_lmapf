import numpy as np
import torch

from token_lmapf.ctde import (
    CentralizedIndividualCritic,
    DecisionTransition,
    _individual_tick_rewards,
    _sample_stratified_roots,
    _variable_duration_gae,
)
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
    expected = 2.0 + 0.9**2 * 3.0 - 1.0 + 0.9**2 * 0.8 * last_delta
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
