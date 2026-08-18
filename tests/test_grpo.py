import numpy as np
import torch

from token_lmapf.constants import apply_action
from token_lmapf.grpo import (
    CounterfactualWorld,
    ExecutorSnapshot,
    HistoricalFrame,
    TrainingRoot,
    _agent_rewards,
    _burn_in_hidden,
    _decision_agents,
    _finalize,
    _issue_codes,
    _policy_inputs,
    _project_with_reservation_pibt,
    _reconstruct_behavior_root,
    _rollout,
    _sampling_quotas,
    _safe_executor_tick,
    _select_sampled_agents,
    _standardize_agent_rewards,
)
from token_lmapf.dynamic_models import DynamicPolicyConfig, RecurrentDualTokenPolicy


def test_counterfactual_reservation_pibt_projects_vertex_conflict():
    world = CounterfactualWorld(
        np.zeros((3, 3), dtype=np.uint8),
        [(1, 0), (1, 2)],
        [[(0, 0)], [(2, 2)]],
    )
    snapshot = ExecutorSnapshot(
        world, [(4,), (3,)], [0, 0], [0, 1], [0, 0],
    )
    applied, interventions = _project_with_reservation_pibt(snapshot, [4, 3])
    destinations = [apply_action(position, action) for position, action in zip(world.positions, applied)]
    assert len(set(destinations)) == 2
    assert interventions == {1}
    _, stats = world.step(applied, stall_threshold=4, interventions=interventions)
    assert stats.safety_interventions == 1


def test_pibt_never_uses_static_obstacle_when_higher_priority_blocks_exit():
    grid = np.zeros((3, 3), dtype=np.uint8)
    grid[0, 1] = grid[1, 2] = grid[2, 1] = 1
    world = CounterfactualWorld(
        grid,
        [(1, 0), (1, 1)],
        [[(1, 2)], [(1, 0)]],
    )
    # Agent 0 has higher tie-break priority and enters agent 1's cell. Agent
    # 1 cannot wait, edge-swap left, or use any of its three obstacle cells.
    snapshot = ExecutorSnapshot(
        world, [(4,), (0,)], [0, 0], [0, 1], [0, 0],
    )
    actions, interventions = _project_with_reservation_pibt(snapshot, [4, 0])
    destinations = [apply_action(position, action) for position, action in zip(world.positions, actions)]
    assert all(grid[destination] == 0 for destination in destinations)
    assert len(set(destinations)) == 2
    world.step(actions, stall_threshold=4, interventions=interventions)


def test_idle_agent_uses_pibt_between_policy_boundaries():
    world = CounterfactualWorld(
        np.zeros((3, 3), dtype=np.uint8), [(1, 0)], [[(1, 2)]]
    )
    snapshot = ExecutorSnapshot(
        world, [None], [0], [None], [0], clock=1,
    )

    actions, interventions = _project_with_reservation_pibt(snapshot, [0])

    assert actions == [4]
    assert interventions == {0}


def test_grpo_inputs_contain_only_current_recurrent_frame():
    world = CounterfactualWorld(
        np.zeros((5, 5), dtype=np.uint8), [(2, 1), (2, 3)], [[(2, 4)], [(2, 0)]]
    )
    snapshot = ExecutorSnapshot(
        world, [None, None], [0, 0], [None, None], [0, 0],
    )

    batch = _policy_inputs(snapshot, [0, 1], radius=2, device=torch.device("cpu"))

    assert set(batch) == {"patch", "dynamic", "distance", "goal"}


def test_counterfactual_clone_does_not_share_mutable_state():
    world = CounterfactualWorld(np.zeros((3, 3), dtype=np.uint8), [(1, 1)], [[(1, 2)]])
    clone = world.clone()
    clone.step([4], stall_threshold=4)
    assert world.positions == [(1, 1)]
    assert clone.positions == [(1, 2)]


def test_single_target_cannot_repeat_completion_reward():
    world = CounterfactualWorld(np.zeros((3, 3), dtype=np.uint8), [(1, 1)], [[(1, 2)]])
    _, first = world.step([4], stall_threshold=4)
    _, second = world.step([0], stall_threshold=4)
    assert first.completions == 1
    assert first.completed_agents == (0,)
    assert second.completions == 0


def test_behavior_policy_old_ratio_is_one():
    logits = torch.tensor([[1.0, 0.0, -1.0]])
    code = torch.tensor([1])
    old = torch.distributions.Categorical(logits=logits).log_prob(code)
    current = torch.distributions.Categorical(logits=logits.clone()).log_prob(code)
    assert torch.allclose((current - old).exp(), torch.ones_like(old))


def test_idle_agents_decide_every_tick_without_boundary_gate():
    world = CounterfactualWorld(np.zeros((3, 3), dtype=np.uint8), [(1, 1)], [[(1, 2)]])
    snapshot = ExecutorSnapshot(
        world, [None], [0], [None], [0], clock=1,
    )
    # No plan boundary: an idle agent decides immediately on every tick.
    assert _decision_agents(snapshot, max_len=4, plan_interval=5) == [0]
    snapshot.clock = 5
    assert _decision_agents(snapshot, max_len=4, plan_interval=5) == [0]


def test_grpo_issuance_commits_one_atom_token():
    grid = np.zeros((3, 4), dtype=np.uint8)
    grid[1, 2] = 1
    world = CounterfactualWorld(grid, [(1, 0)], [[(2, 3)]])
    snapshot = ExecutorSnapshot(
        world, [None], [0], [None], [0],
    )

    class FakeTokenizer:
        config = type("Config", (), {"max_len": 3})()
        coordination_codebook_size = 2

        def split_codes(self, codes):
            return codes // 2, codes % 2

        def geometry_codebook(self, codes):
            return codes[:, None].float()

        def coordination_codebook(self, codes):
            return torch.zeros(len(codes), 1)

        def decode_step(self, patch, distance, geometry, coordination, dynamic=None, recurrent_context=None):
            assert dynamic.shape == patch.shape
            assert recurrent_context.shape == (1, 16)
            logits = torch.zeros(patch.shape[0], 5)
            logits[:, 4] = 10.0  # RIGHT
            return logits

    batch = {
        "patch": torch.zeros(1, 1, 3, 3), "dynamic": torch.zeros(1, 1, 3, 3),
        "distance": torch.zeros(1, 1, 3, 3),
    }
    _issue_codes(snapshot, [0], torch.tensor([1]), FakeTokenizer(), batch, torch.ones(1, 16))
    assert snapshot.active_actions[0] == (4,)
    assert snapshot.active_codes[0] == 1


def test_finalize_clears_active_token_without_legacy_history():
    world = CounterfactualWorld(np.zeros((4, 4), dtype=np.uint8), [(2, 1)], [[(2, 3)]])
    snapshot = ExecutorSnapshot(
        world, [(4, 4)], [1], [2], [world._distance(0, (2, 1))],
    )
    world.positions[0] = (2, 2)
    _finalize(snapshot, 0, "interrupted", max_len=4)
    assert snapshot.active_actions[0] is None
    assert snapshot.active_codes[0] is None
    assert snapshot.cursors[0] == 0


def test_agent_reward_reads_only_selected_agent_statistics():
    world = CounterfactualWorld(
        np.zeros((3, 4), dtype=np.uint8), [(1, 0), (2, 0)], [[(1, 2)], [(2, 3)]]
    )
    _, stats = world.step([4, 4], stall_threshold=4)
    weights = {"completion": 8, "progress": 1, "safety_intervention": 3, "stall": 1}
    assert _agent_rewards(stats, [0], weights).tolist() == [1.0]
    stats.per_agent_completion[1] = 1000
    stats.per_agent_progress[1] = 1000
    stats.per_agent_safety_intervention[1] = 1000
    stats.per_agent_stall[1] = 1000
    assert _agent_rewards(stats, [0], weights).tolist() == [1.0]


def _selection_snapshot(count=64):
    positions = [(row, col) for row in range(8) for col in range(8)][:count]
    world = CounterfactualWorld(
        np.zeros((8, 8), dtype=np.uint8), positions,
        [[position] for position in positions],
    )
    return ExecutorSnapshot(
        world, [None] * count, [0] * count, [None] * count, [0] * count,
    )


def test_hierarchical_sampling_uses_9_5_2_and_never_leaves_decision_set():
    snapshot = _selection_snapshot()
    snapshot.world.stall_ticks[:20] = [4] * 20
    decisions = list(range(48))
    selected, counts = _select_sampled_agents(
        snapshot, decisions, 16, 4,
        {"decision_boundary": .60, "stalled": .30, "random": .10},
        rng=__import__("random").Random(7),
    )
    assert _sampling_quotas(16, {"decision_boundary": .60, "stalled": .30, "random": .10}) == {
        "decision_boundary": 9, "stalled": 5, "random": 2,
    }
    assert _sampling_quotas(7, {"decision_boundary": .50, "stalled": .25, "random": .25}) == {
        "decision_boundary": 3, "stalled": 2, "random": 2,
    }
    assert counts == {"stalled": 5, "decision_boundary": 9, "random": 2}
    assert len(selected) == len(set(selected)) == 16
    assert set(selected) <= set(decisions)


def test_hierarchical_sampling_backfills_short_high_value_pools():
    snapshot = _selection_snapshot(24)
    snapshot.world.stall_ticks[:2] = [4, 4]
    selected, counts = _select_sampled_agents(
        snapshot, list(range(24)), 16, 4,
        {"decision_boundary": .60, "stalled": .30, "random": .10},
        rng=__import__("random").Random(3),
    )
    assert len(selected) == 16
    assert counts == {"stalled": 2, "decision_boundary": 12, "random": 2}


def test_sampling_all_candidates_when_fewer_than_budget():
    snapshot = _selection_snapshot(5)
    snapshot.world.stall_ticks[:2] = [4, 4]
    selected, counts = _select_sampled_agents(snapshot, [0, 2, 4], 16, 4, {})
    assert selected == [0, 2, 4]
    assert counts == {"stalled": 1, "decision_boundary": 2, "random": 0}


def test_exhausted_agents_never_decide_and_idle_is_immediate():
    snapshot = _selection_snapshot(3)
    snapshot.world.exhausted[1] = True
    assert _decision_agents(snapshot, 4, 5) == [0, 2]
    snapshot.clock = 1
    assert _decision_agents(snapshot, 4, 5) == [0, 2]


def test_agent_grpo_shapes_zero_variance_and_independent_ratios():
    rewards = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
    rewards[:, 3] = 2.0
    advantages = _standardize_agent_rewards(rewards)
    old_logp = torch.zeros(8, 16)
    new_logp = torch.zeros(8, 16)
    new_logp[:, 0] = .2
    ratios = (new_logp - old_logp).exp()
    assert advantages.shape == ratios.shape == (8, 16)
    assert torch.equal(advantages[:, 3], torch.zeros(8))
    assert torch.isfinite(advantages).all()
    assert torch.allclose(ratios[:, 1:], torch.ones(8, 15))


def test_gru_burn_in_matches_sequential_tick_execution():
    torch.manual_seed(4)
    policy = RecurrentDualTokenPolicy(DynamicPolicyConfig(
        geometry_codebook_size=4, coordination_codebook_size=2, hidden_dim=8, dropout=0.0,
    )).eval()
    world = CounterfactualWorld(np.zeros((5, 5), dtype=np.uint8), [(2, 2)], [[(4, 4)]])
    root = TrainingRoot(world, (
        HistoricalFrame(0, ((1, 1),), ((4, 4),), (4,)),
        HistoricalFrame(1, ((1, 2),), ((4, 4),), (4,)),
    ), clock=2)
    rebuilt = _burn_in_hidden(policy, root, 2, torch.device("cpu"))
    manual = None
    snapshot = ExecutorSnapshot(world.clone(), [None], [0], [None], [0])
    for frame in root.history:
        snapshot.world.positions = list(frame.positions)
        snapshot.world.goals = list(frame.goals)
        batch = _policy_inputs(snapshot, [0], 2, torch.device("cpu"))
        _, manual, _ = policy(
            batch["patch"], batch["goal"], batch["dynamic"], batch["distance"],
            hidden=manual, return_state=True,
        )
    assert torch.allclose(rebuilt, manual)


def test_sibling_clones_start_identically_and_are_independent():
    snapshot = _selection_snapshot(3)
    snapshot.world.stall_ticks = [4, 1, 0]
    snapshot.world.goal_ages = [7, 2, 1]
    snapshot.recurrent_hidden = torch.randn(3, 5)
    first, second = snapshot.clone(), snapshot.clone()
    assert first.world.positions == second.world.positions
    assert first.world.stall_ticks == second.world.stall_ticks
    assert first.world.goal_ages == second.world.goal_ages
    assert torch.equal(first.recurrent_hidden, second.recurrent_hidden)
    first.world.stall_ticks[0] = 0
    first.recurrent_hidden[0, 0] = 99
    assert second.world.stall_ticks[0] == 4
    assert second.recurrent_hidden[0, 0] != 99


def test_rollout_projects_static_vertex_and_edge_conflicts():
    world = CounterfactualWorld(
        np.zeros((3, 3), dtype=np.uint8), [(1, 0), (1, 2)], [[(0, 0)], [(2, 2)]],
    )
    snapshot = ExecutorSnapshot(world, [None, None], [0, 0], [None, None], [0, 0])

    class FakePolicy:
        def __call__(self, patch, goal, dynamic, distance, hidden=None, return_state=False):
            state = torch.zeros(patch.shape[0], 4)
            logits = torch.tensor([[1.0, 0.0]], dtype=patch.dtype).repeat(patch.shape[0], 1)
            return (logits, state, torch.zeros(patch.shape[0])) if return_state else logits

    class FakeTokenizer:
        config = type("Config", (), {"max_len": 1})()
        coordination_codebook_size = 2

        def split_codes(self, codes):
            return codes // 2, codes % 2

        def geometry_codebook(self, codes):
            return torch.zeros(len(codes), 1)

        def coordination_codebook(self, codes):
            return codes[:, None].float()

        def decode_step(self, patch, distance, geometry, coordination, dynamic=None, recurrent_context=None):
            del patch, distance, geometry, dynamic, recurrent_context
            actions = torch.where(coordination[:, 0] < 0.5, torch.tensor(4.0), torch.tensor(3.0))
            logits = torch.zeros(len(coordination), 5)
            logits.scatter_(1, actions.long()[:, None], 10.0)
            return logits

    stats = _rollout(
        snapshot, [0, 1], torch.tensor([0, 1]), FakePolicy(), FakeTokenizer(),
        radius=1, horizon=3, stall_threshold=4, plan_interval=1, device=torch.device("cpu"),
    )
    assert stats.safety_interventions >= 1


def test_behavior_reconstruction_preserves_inflight_token_at_root_boundary():
    world = CounterfactualWorld(
        np.zeros((4, 12), dtype=np.uint8), [(1, 5)], [[(1, 11)]],
    )
    root = TrainingRoot(world, tuple(
        HistoricalFrame(tick, ((1, tick),), ((1, 11),), (4,)) for tick in range(5)
    ), clock=5)

    class FakePolicy:
        def __call__(self, patch, goal, dynamic, distance, hidden=None, return_state=False):
            state = torch.zeros(patch.shape[0], 4)
            logits = torch.tensor([[1.0, 0.0]], dtype=patch.dtype).repeat(patch.shape[0], 1)
            return (logits, state, torch.zeros(patch.shape[0])) if return_state else logits

    class FakeTokenizer:
        config = type("Config", (), {"max_len": 10})()
        coordination_codebook_size = 2

        def split_codes(self, codes):
            return codes // 2, codes % 2

        def geometry_codebook(self, codes):
            return torch.zeros(len(codes), 1)

        def coordination_codebook(self, codes):
            return torch.zeros(len(codes), 1)

        def decode_step(self, patch, distance, geometry, coordination, dynamic=None, recurrent_context=None):
            logits = torch.zeros(patch.shape[0], 5)
            logits[:, 4] = 10.0  # RIGHT
            return logits

    snapshot = _reconstruct_behavior_root(
        root, FakePolicy(), FakeTokenizer(), radius=1, plan_interval=5, device=torch.device("cpu"),
    )
    assert snapshot.clock == 5
    # Stepwise replay: one atom issued at the first tick, then one appended
    # per tick (5 frames -> 5 atoms executed, cursor at the append frontier).
    assert snapshot.active_actions[0] == (4,) * 5
    assert snapshot.cursors[0] == 5
    assert _decision_agents(snapshot, max_len=10, plan_interval=5) == []


def test_gru_burn_in_resets_changed_goal_rows_before_root():
    class AccumulatingPolicy:
        def __call__(self, patch, goal, dynamic, distance, hidden=None, return_state=False):
            del dynamic, distance
            state = torch.ones(patch.shape[0], 2) if hidden is None else hidden + 1
            logits = torch.zeros(patch.shape[0], 2)
            return (logits, state, torch.zeros(patch.shape[0])) if return_state else logits

    grid = np.zeros((4, 4), dtype=np.uint8)
    from token_lmapf.geometry import distance_field
    world = CounterfactualWorld(
        grid, [(1, 1), (2, 2)], [[(3, 3)], [(0, 0)]],
        distance_fields={goal: distance_field(grid, goal) for goal in ((3, 3), (3, 0), (0, 0))},
    )
    root = TrainingRoot(world, (
        HistoricalFrame(0, ((1, 0), (2, 1)), ((3, 3), (3, 0)), (4, 4)),
        HistoricalFrame(1, ((1, 1), (2, 2)), ((3, 3), (3, 0)), (0, 0)),
    ), clock=2)
    hidden = _burn_in_hidden(AccumulatingPolicy(), root, 1, torch.device("cpu"))
    # Agent 0 keeps its goal and two accumulated frames; agent 1 changes goal
    # at the root and must begin the root frame from a zero state.
    assert torch.equal(hidden[0], torch.tensor([2.0, 2.0]))
    assert torch.equal(hidden[1], torch.tensor([0.0, 0.0]))


def test_executor_resets_gru_row_when_agent_completes_task():
    world = CounterfactualWorld(
        np.zeros((3, 4), dtype=np.uint8), [(1, 0)], [[(1, 1), (1, 3)]],
    )
    snapshot = ExecutorSnapshot(
        world, [(4,)], [0], [1], [1], recurrent_hidden=torch.ones(1, 3),
    )
    stats = _safe_executor_tick(snapshot, [4], max_len=1, stall_threshold=4)
    assert stats.completed_agents == (0,)
    assert world.goals[0] == (1, 3)
    assert torch.equal(snapshot.recurrent_hidden, torch.zeros(1, 3))
