"""Individual-reward CTDE training for the recurrent token policy.

The actor is decentralized and consumes exactly the observations used online.
An agent-specific centralized critic pools all actor states, but every return
and advantage is computed exclusively from that agent's own reward stream.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .constants import WAIT
from .dynamic_models import DynamicDualVQVAE, RecurrentDualTokenPolicy, load_dynamic_policy
from .grpo import (
    ExecutorSnapshot,
    TrainingRoot,
    _decision_agents,
    _issue_codes,
    _load_training_roots,
    _policy_inputs,
    _reconstruct_behavior_root,
    _safe_executor_tick,
)


class CentralizedIndividualCritic(nn.Module):
    """Permutation-invariant global context with one value per focal agent."""

    def __init__(self, actor_hidden_dim: int, critic_hidden_dim: int = 256):
        super().__init__()
        self.actor_hidden_dim = int(actor_hidden_dim)
        self.critic_hidden_dim = int(critic_hidden_dim)
        input_dim = 3 * self.actor_hidden_dim + 2
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self.critic_hidden_dim),
            nn.GELU(),
            nn.Linear(self.critic_hidden_dim, self.critic_hidden_dim),
            nn.GELU(),
            nn.Linear(self.critic_hidden_dim, 1),
        )

    @staticmethod
    def global_context(states: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        if states.ndim != 2 or active.ndim != 1 or len(states) != len(active):
            raise ValueError("states and active must have shapes [agents, hidden] and [agents]")
        weights = active.to(states.dtype)[:, None]
        count = weights.sum().clamp_min(1.0)
        mean = (states * weights).sum(0) / count
        masked = states.masked_fill(~active[:, None], -torch.inf)
        maximum = masked.max(0).values
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        total = max(1, len(states))
        scale = states.new_tensor((float(count) / total, math.log1p(total) / math.log(193.0)))
        return torch.cat((mean, maximum, scale), 0)

    def forward(self, local_states: torch.Tensor, global_contexts: torch.Tensor) -> torch.Tensor:
        if local_states.ndim != 2 or global_contexts.ndim != 2:
            raise ValueError("critic inputs must be two-dimensional")
        return self.network(torch.cat((local_states, global_contexts), -1)).squeeze(-1)

    def values(self, states: torch.Tensor, active: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.global_context(states, active)
        contexts = context[None].expand(len(states), -1)
        return self(states, contexts), contexts

    def checkpoint(self) -> dict:
        return {
            "actor_hidden_dim": self.actor_hidden_dim,
            "critic_hidden_dim": self.critic_hidden_dim,
            "state_dict": self.state_dict(),
        }


@dataclass
class DecisionTransition:
    patch: torch.Tensor
    goal: torch.Tensor
    dynamic: torch.Tensor
    distance: torch.Tensor
    hidden: torch.Tensor
    action: int
    old_logp: float
    value: float
    local_state: torch.Tensor
    global_context: torch.Tensor
    reward: float = 0.0
    duration: int = 0
    advantage: float = 0.0
    return_: float = 0.0


@dataclass
class CTDERollout:
    transitions: list[DecisionTransition]
    completions: float
    progress: float
    safety_interventions: float
    stalls: float
    ticks: int
    num_agents: int
    # Individual congestion proxy: mean goal age over non-exhausted agents.
    # Unlike ``stall`` (near-zero after training), this tracks agents that
    # keep moving but are slowed down by congestion (HANDOFF issue 6).
    mean_goal_age: float = 0.0


def _individual_tick_rewards(stats, reward_weights: dict) -> np.ndarray:
    progress = stats.per_agent_progress
    if bool(reward_weights.get("follower_style", False)):
        # Follower-style intrinsic: only goal-directed motion earns reward.
        # Retreat/displacement (negative progress) yields nothing, mirroring
        # Follower's "reached the next waypoint" 0/1 signal on the global
        # shortest path (preprocessing.py: intrinsic_target_reward 0.01, env
        # reward overwritten, no safety/completion/stall terms).
        progress = np.maximum(progress, 0.0)
    return (
        float(reward_weights.get("completion", 8.0)) * stats.per_agent_completion
        + float(reward_weights.get("progress", 0.25)) * progress
        - float(reward_weights.get("safety_intervention", 3.0))
        * stats.per_agent_safety_intervention
        - float(reward_weights.get("stall", 0.5)) * stats.per_agent_stall
    ).astype(np.float32)


def _variable_duration_gae(
    sequences: list[list[DecisionTransition]],
    bootstrap_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> None:
    """Compute semi-Markov GAE without mixing rewards between agents."""
    for agent, sequence in enumerate(sequences):
        next_value = float(bootstrap_values[agent])
        next_advantage = 0.0
        for transition in reversed(sequence):
            discount = gamma ** max(1, transition.duration)
            trace_discount = discount * gae_lambda
            delta = transition.reward + discount * next_value - transition.value
            transition.advantage = delta + trace_discount * next_advantage
            transition.return_ = transition.advantage + transition.value
            next_value = transition.value
            next_advantage = transition.advantage


@torch.no_grad()
def collect_ctde_rollout(
    root: TrainingRoot,
    actor: RecurrentDualTokenPolicy,
    critic: CentralizedIndividualCritic,
    tokenizer: DynamicDualVQVAE,
    radius: int,
    horizon: int,
    stall_threshold: int,
    plan_interval: int,
    reward_weights: dict,
    reward_scale: float,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
) -> CTDERollout:
    snapshot = _reconstruct_behavior_root(root, actor, tokenizer, radius, plan_interval, device)
    count = len(snapshot.world.positions)
    sequences: list[list[DecisionTransition]] = [[] for _ in range(count)]
    pending: list[DecisionTransition | None] = [None] * count
    totals = np.zeros(4, dtype=np.float64)
    totals_goal_age = 0.0

    for _ in range(horizon):
        decisions = _decision_agents(snapshot, tokenizer.config.max_len, plan_interval)
        agents = list(range(count))
        batch = _policy_inputs(snapshot, agents, radius, device)
        hidden_before = snapshot.recurrent_hidden
        if hidden_before is None:
            hidden_before = torch.zeros(
                count, actor.config.hidden_dim, dtype=batch["goal"].dtype, device=device,
            )
        logits, states, _ = actor(
            batch["patch"], batch["goal"], batch["dynamic"], batch["distance"],
            hidden=hidden_before, return_state=True,
        )
        snapshot.recurrent_hidden = states.detach()
        active = torch.as_tensor(
            [not exhausted for exhausted in snapshot.world.exhausted], dtype=torch.bool, device=device,
        )
        values, contexts = critic.values(states.detach(), active)

        if decisions:
            rows = torch.as_tensor(decisions, dtype=torch.long, device=device)
            decision_logits = logits.index_select(0, rows)
            distribution = torch.distributions.Categorical(logits=decision_logits)
            codes = distribution.sample()
            log_probs = distribution.log_prob(codes)
            decision_batch = {name: value.index_select(0, rows) for name, value in batch.items()}
            for row, agent in enumerate(decisions):
                transition = DecisionTransition(
                    patch=decision_batch["patch"][row].detach().cpu(),
                    goal=decision_batch["goal"][row].detach().cpu(),
                    dynamic=decision_batch["dynamic"][row].detach().cpu(),
                    distance=decision_batch["distance"][row].detach().cpu(),
                    hidden=hidden_before[agent].detach().cpu(),
                    action=int(codes[row]),
                    old_logp=float(log_probs[row]),
                    value=float(values[agent]),
                    local_state=states[agent].detach().cpu(),
                    global_context=contexts[agent].detach().cpu(),
                )
                sequences[agent].append(transition)
                pending[agent] = transition
            _issue_codes(
                snapshot, decisions, codes, tokenizer, decision_batch, states.index_select(0, rows),
            )

        proposed = [
            WAIT if actions is None else actions[snapshot.cursors[agent]]
            for agent, actions in enumerate(snapshot.active_actions)
        ]
        stats = _safe_executor_tick(snapshot, proposed, tokenizer.config.max_len, stall_threshold)
        rewards = reward_scale * _individual_tick_rewards(stats, reward_weights)
        for agent, transition in enumerate(pending):
            if transition is not None:
                transition.reward += float(rewards[agent])
                transition.duration += 1
        totals += (
            stats.completions, stats.progress, stats.safety_interventions, stats.stalls,
        )
        ages = [snapshot.world.goal_ages[agent] for agent in range(count) if not snapshot.world.exhausted[agent]]
        if ages:
            totals_goal_age += float(np.mean(ages))

    final_batch = _policy_inputs(snapshot, list(range(count)), radius, device)
    final_hidden = snapshot.recurrent_hidden
    if final_hidden is None:
        final_hidden = torch.zeros(count, actor.config.hidden_dim, device=device)
    _, final_states, _ = actor(
        final_batch["patch"], final_batch["goal"], final_batch["dynamic"],
        final_batch["distance"], hidden=final_hidden, return_state=True,
    )
    active = torch.as_tensor(
        [not exhausted for exhausted in snapshot.world.exhausted], dtype=torch.bool, device=device,
    )
    bootstrap, _ = critic.values(final_states.detach(), active)
    bootstrap = bootstrap.masked_fill(~active, 0).cpu().numpy()
    _variable_duration_gae(sequences, bootstrap, gamma, gae_lambda)
    transitions = [transition for sequence in sequences for transition in sequence]
    return CTDERollout(
        transitions, float(totals[0]), float(totals[1]), float(totals[2]),
        float(totals[3]), horizon, count,
        mean_goal_age=float(totals_goal_age / max(horizon, 1)),
    )


def _stack_rollouts(rollouts: list[CTDERollout], device: torch.device) -> dict[str, torch.Tensor]:
    transitions = [item for rollout in rollouts for item in rollout.transitions]
    if not transitions:
        raise RuntimeError("CTDE rollout produced no decision transitions")
    tensor_fields = ("patch", "goal", "dynamic", "distance", "hidden", "local_state", "global_context")
    batch = {
        name: torch.stack([getattr(item, name) for item in transitions]).to(device)
        for name in tensor_fields
    }
    batch.update({
        "actions": torch.as_tensor([item.action for item in transitions], dtype=torch.long, device=device),
        "old_logp": torch.as_tensor([item.old_logp for item in transitions], dtype=torch.float32, device=device),
        "advantages": torch.as_tensor([item.advantage for item in transitions], dtype=torch.float32, device=device),
        "returns": torch.as_tensor([item.return_ for item in transitions], dtype=torch.float32, device=device),
        "durations": torch.as_tensor([item.duration for item in transitions], dtype=torch.float32, device=device),
    })
    advantages = batch["advantages"]
    batch["advantages"] = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    return batch


def _checkpoint_decision(
    best_throughput: float,
    val_throughput: float,
    patience: int,
    val_patience: int,
) -> tuple[bool, int, bool]:
    """Decide whether the current checkpoint beats the best validation run.

    Returns ``(improved, patience, early_stop)``. ``patience`` counts
    consecutive validation rounds without an improvement; training stops once
    it reaches ``val_patience``.
    """
    if val_patience < 1:
        raise ValueError("ctde.val_patience must be positive")
    improved = val_throughput > best_throughput
    patience = 0 if improved else patience + 1
    return improved, patience, patience >= val_patience


def _logits_difference(
    logits: torch.Tensor, reference_logits: torch.Tensor,
) -> tuple[int, float]:
    """Top-1 token disagreement count and mean KL(actor || reference)."""
    if logits.shape != reference_logits.shape:
        raise ValueError("logits and reference_logits must have the same shape")
    disagreements = int((logits.argmax(-1) != reference_logits.argmax(-1)).sum())
    actor = torch.softmax(logits, -1)
    kl = (actor * (torch.log_softmax(logits, -1) - torch.log_softmax(reference_logits, -1))).sum(-1).mean()
    return disagreements, float(kl)


@torch.no_grad()
def measure_policy_divergence(
    actor: RecurrentDualTokenPolicy,
    reference: RecurrentDualTokenPolicy,
    roots: list[TrainingRoot],
    tokenizer: DynamicDualVQVAE,
    radius: int,
    plan_interval: int,
    stall_threshold: int,
    device: torch.device,
    horizon: int = 64,
    sample_size: int = 4,
    seed: int = 0,
) -> dict:
    """Top-1 token disagreement and full-policy KL against a reference.

    Both models see identical decision inputs; the actor drives the replay so
    the metric reflects the policy's own behavior (HANDOFF issue 4: single
    rounds look stable while 75 rounds of updates still drift online behavior).
    """
    rng = random.Random(seed)
    chosen = rng.sample(roots, min(sample_size, len(roots)))
    decisions_total = 0
    disagreements = 0
    kl_sum = 0.0
    kl_rounds = 0
    for root in chosen:
        snapshot = _reconstruct_behavior_root(root, actor, tokenizer, radius, plan_interval, device)
        count = len(snapshot.world.positions)
        for _ in range(horizon):
            decisions = _decision_agents(snapshot, tokenizer.config.max_len, plan_interval)
            batch = _policy_inputs(snapshot, list(range(count)), radius, device)
            hidden = snapshot.recurrent_hidden
            if hidden is None:
                hidden = torch.zeros(count, actor.config.hidden_dim, dtype=batch["goal"].dtype, device=device)
            logits, states, _ = actor(
                batch["patch"], batch["goal"], batch["dynamic"], batch["distance"],
                hidden=hidden, return_state=True,
            )
            snapshot.recurrent_hidden = states.detach()
            if not decisions:
                proposed = [
                    WAIT if actions is None else actions[snapshot.cursors[agent]]
                    for agent, actions in enumerate(snapshot.active_actions)
                ]
                _safe_executor_tick(snapshot, proposed, tokenizer.config.max_len, stall_threshold)
                continue
            rows = torch.as_tensor(decisions, dtype=torch.long, device=device)
            decision_batch = {name: value.index_select(0, rows) for name, value in batch.items()}
            reference_logits = reference(
                decision_batch["patch"], decision_batch["goal"], decision_batch["dynamic"],
                decision_batch["distance"], hidden=hidden.index_select(0, rows),
            )
            decision_logits = logits.index_select(0, rows)
            round_disagreements, round_kl = _logits_difference(decision_logits, reference_logits)
            disagreements += round_disagreements
            kl_sum += round_kl
            decisions_total += len(decisions)
            kl_rounds += 1
            _issue_codes(
                snapshot, decisions, decision_logits.argmax(-1), tokenizer,
                decision_batch, states.index_select(0, rows),
            )
            proposed = [
                WAIT if actions is None else actions[snapshot.cursors[agent]]
                for agent, actions in enumerate(snapshot.active_actions)
            ]
            _safe_executor_tick(snapshot, proposed, tokenizer.config.max_len, stall_threshold)
    return {
        "disagreement": float(disagreements / max(decisions_total, 1)),
        "decisions": decisions_total,
        "kl": float(kl_sum / max(kl_rounds, 1)),
    }


def _validation_jobs(full_config: dict) -> list[tuple]:
    """Fixed validation scenarios from the reserved val split.

    The val window ``[train_episodes, train_episodes + val_episodes)`` is
    never read by the final test evaluation, so checkpoint selection based on
    these scenarios cannot leak into the reported test numbers.
    """
    from .evaluation import _held_out_splits, _native_jobs

    val_start, val_count = _held_out_splits(full_config["data"])["val"]
    count = int(full_config.get("ctde", {}).get("val_episodes", min(4, val_count)))
    agent_counts = full_config.get("ctde", {}).get("val_agent_counts")
    return list(_native_jobs(
        full_config, start_offset=val_start, count=count, agent_counts=agent_counts,
    ))


def _run_validation_rows(
    controller,
    jobs: list[tuple],
    steps: int,
    seed: int,
    patch_radius: int,
    *,
    registry,
    create_env_base,
    Environment,
) -> list[dict]:
    """Run one greedy Token controller over the fixed validation scenarios.

    Mirrors the native evaluation loop in evaluation.run_online_evaluation
    (same env construction, soft collisions, restart-on-target) without the
    RHCR/Follower baselines, so validation throughput is measured the same
    way as the final test metric.
    """
    from .pogema_benchmark import _map_size, run_controller, wrap_global_guidance
    from .pogema_data import _register_maps_once

    rows = []
    for experiment, maps, scenario_index, scenario, num_agents in jobs:
        _register_maps_once(registry, maps)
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
            max_episode_steps=steps,
            obs_radius=patch_radius,
            observation_type="POMAPF",
            collision_system="soft",
            on_target="restart",
            seed=int(scenario.get("seed", seed)),
            with_animation=False,
        )
        env = wrap_global_guidance(create_env_base(env_config))
        if hasattr(controller, "reset_states"):
            controller.reset_states()
        metrics, execution = run_controller(env, controller, steps)
        rows.append({
            "experiment": experiment,
            "scenario_index": int(scenario_index),
            "num_agents": int(num_agents),
            "throughput": float(metrics.get("avg_throughput", 0.0)),
            "runtime": float(metrics.get("runtime", 0.0)),
            "interruptions": float(metrics.get("token_interruptions", 0.0)),
            "pibt_failures": float(metrics.get("token_pibt_failures", 0.0)),
            "steps": int(execution.get("steps", 0)),
        })
    return rows


def validate_ctde_checkpoint(
    actor: RecurrentDualTokenPolicy,
    full_config: dict,
    run_dir: Path,
    device: torch.device,
) -> dict:
    """Greedy-actor throughput on the fixed validation scenarios.

    The metric is used only for checkpoint selection and analysis; it never
    enters the individual reward, so the "does individual self-interest
    produce coordination" research question stays unpolluted.
    """
    from .pogema_benchmark import _load_benchmark
    from .pogema_integration import TokenLMAPFConfig, TokenLMAPFInference

    val_path = run_dir / "models" / "policy_event_prefix_ctde_val.pt"
    val_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor.checkpoint(), val_path)
    benchmark_root = Path(full_config.get("pogema", {}).get("benchmark_root", "pogema-benchmark"))
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    inference = full_config.get("evaluation", {})
    controller = TokenLMAPFInference(TokenLMAPFConfig(
        name="TokenLMAPF",
        tokenizer_path=str(run_dir / "models" / "tokenizer_event_prefix.pt"),
        policy_path=str(val_path),
        patch_radius=int(full_config["data"]["patch_radius"]),
        plan_interval=int(full_config.get("ctde", {}).get("plan_interval", 5)),
        inference_threads=int(inference.get("inference_threads", 1)),
        device=str(inference.get("inference_device", device)),
        interrupt_threshold=float(inference.get("interrupt_threshold", 0.5)),
        interrupt_min_ticks=int(inference.get("interrupt_min_ticks", 1)),
    ))
    jobs = _validation_jobs(full_config)
    steps = int(inference.get("steps", 128))
    rows = _run_validation_rows(
        controller, jobs, steps, int(full_config["seed"]),
        int(full_config["data"]["patch_radius"]),
        registry=registry, create_env_base=create_env_base, Environment=Environment,
    )
    by_agents: dict[str, list[float]] = {}
    for row in rows:
        by_agents.setdefault(str(row["num_agents"]), []).append(row["throughput"])
    return {
        "throughput": float(np.mean([row["throughput"] for row in rows])) if rows else 0.0,
        "runtime": float(np.mean([row["runtime"] for row in rows])) if rows else 0.0,
        "interruptions": float(np.mean([row["interruptions"] for row in rows])) if rows else 0.0,
        "pibt_failures": float(np.mean([row["pibt_failures"] for row in rows])) if rows else 0.0,
        "episodes": len(rows),
        "by_agents": {count: float(np.mean(values)) for count, values in sorted(by_agents.items())},
        "rows": rows,
    }


def _load_ctde_roots(data_dir: Path, cfg: dict) -> list[TrainingRoot]:
    roots: list[TrainingRoot] = []
    for count in cfg.get("train_agent_counts", [32, 48, 64]):
        roots.extend(_load_training_roots(
            data_dir, int(count), int(cfg.get("state_stride", 5)),
            int(cfg.get("gru_burn_in_ticks", 16)), int(cfg.get("plan_interval", 5)),
        ))
    if not roots:
        raise ValueError("no CTDE roots are available")
    return roots


def _sample_stratified_roots(
    roots: list[TrainingRoot], train_agent_counts: list[int], count: int,
) -> list[TrainingRoot]:
    """Cover every configured density before filling remaining rollout slots."""
    if count < 1:
        raise ValueError("ctde.rollouts_per_iteration must be positive")
    pools = {
        int(agent_count): [root for root in roots if len(root.world.positions) == int(agent_count)]
        for agent_count in train_agent_counts
    }
    missing = [agent_count for agent_count, pool in pools.items() if not pool]
    if missing:
        raise ValueError(f"no CTDE roots for agent counts: {missing}")
    chosen = [random.choice(pools[agent_count]) for agent_count in pools]
    if len(chosen) > count:
        return random.sample(chosen, count)
    while len(chosen) < count:
        chosen.append(random.choice(roots))
    random.shuffle(chosen)
    return chosen


def train_ctde(
    tokenizer: DynamicDualVQVAE,
    policy_path: Path,
    data_dir: Path,
    run_dir: Path,
    cfg: dict,
    patch_radius: int,
    device: torch.device,
    seed: int,
    full_config: dict | None = None,
) -> tuple[Path, dict]:
    """Train a decentralized token actor with an individual-return centralized critic.

    When ``full_config`` is given and ``cfg.val_every > 0``, a small fixed
    validation set (the reserved val split, disjoint from the final test
    scenarios) is run every ``val_every`` iterations with the greedy actor.
    The best-validation checkpoint is saved as ``*_best.pt`` and training
    stops early after ``val_patience`` consecutive rounds without an
    improvement. Validation throughput is used only for checkpoint selection
    and analysis; it never enters the individual reward.
    """
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    actor = load_dynamic_policy(str(policy_path), device)
    critic = CentralizedIndividualCritic(
        actor.config.hidden_dim, int(cfg.get("critic_hidden_dim", 256)),
    ).to(device)
    roots = _load_ctde_roots(data_dir, cfg)

    val_every = int(cfg.get("val_every", 0))
    val_patience = int(cfg.get("val_patience", 4))
    if val_every > 0 and full_config is None:
        raise ValueError("ctde.val_every > 0 requires the full config (validation scenario split)")
    sft_reference = None
    if val_every > 0:
        sft_reference = load_dynamic_policy(str(policy_path), device)

    backbone = list(actor.shared_context.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    heads = [parameter for parameter in actor.parameters() if id(parameter) not in backbone_ids]
    actor_lr = float(cfg.get("actor_learning_rate", 1e-5))
    actor_optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": actor_lr * float(cfg.get("backbone_lr_scale", 0.1))},
        {"params": heads, "lr": actor_lr},
    ])
    critic_optimizer = torch.optim.AdamW(
        critic.parameters(), lr=float(cfg.get("critic_learning_rate", 3e-4)),
    )
    checkpoint = run_dir / "models" / "policy_event_prefix_ctde.pt"
    best_checkpoint = run_dir / "models" / "policy_event_prefix_ctde_best.pt"
    best_critic_path = run_dir / "models" / "critic_event_prefix_ctde_best.pt"
    training_checkpoint = run_dir / "models" / "ctde_training.pt"
    metrics_path = run_dir / "metrics" / "ctde.json"
    validation_path = run_dir / "metrics" / "ctde_validation.json"
    metrics: list[dict] = []
    validation_history: list[dict] = []
    best_val_throughput = -math.inf
    best_iteration = 0
    best_snapshot: dict | None = None
    patience = 0
    start_iteration = 1
    if bool(cfg.get("resume", True)) and training_checkpoint.exists():
        state = torch.load(training_checkpoint, map_location=device, weights_only=True)
        actor.load_state_dict(state["actor_state"])
        critic.load_state_dict(state["critic_state"])
        actor_optimizer.load_state_dict(state["actor_optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        metrics = list(state.get("metrics", []))
        start_iteration = int(state["iteration"]) + 1
        actor_optimizer.param_groups[0]["lr"] = actor_lr * float(cfg.get("backbone_lr_scale", 0.1))
        actor_optimizer.param_groups[1]["lr"] = actor_lr
        critic_optimizer.param_groups[0]["lr"] = float(cfg.get("critic_learning_rate", 3e-4))
        best = state.get("best")
        if isinstance(best, dict) and best.get("throughput") is not None:
            best_val_throughput = float(best["throughput"])
            best_iteration = int(best.get("iteration", 0))
            patience = int(best.get("patience", 0))
            best_snapshot = {
                key: best[key] for key in (
                    "actor_state", "critic_state", "actor_optimizer", "critic_optimizer",
                )
            }
        if validation_path.exists():
            validation_history = list(
                json.loads(validation_path.read_text(encoding="utf-8")).get("rounds", [])
            )

    clip = float(cfg.get("clip_epsilon", 0.2))
    entropy_weight = float(cfg.get("entropy_weight", 0.01))
    value_weight = float(cfg.get("value_weight", 0.5))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    rollout_horizon = int(cfg.get("rollout_horizon", 128))
    rollouts_per_iteration = int(cfg.get("rollouts_per_iteration", 4))
    minibatch_size = int(cfg.get("minibatch_size", 512))
    gamma = float(cfg.get("gamma", 0.99))
    gae_lambda = float(cfg.get("gae_lambda", 0.95))
    plan_interval = int(cfg.get("plan_interval", 5))
    stall_threshold = int(cfg.get("stall_threshold", 4))

    for iteration in range(start_iteration, int(cfg.get("iterations", 200)) + 1):
        started = time.perf_counter()
        behavior = copy.deepcopy(actor).eval()
        critic.eval()
        chosen_roots = _sample_stratified_roots(
            roots, [int(value) for value in cfg.get("train_agent_counts", [32, 48, 64])],
            min(rollouts_per_iteration, len(roots)),
        )
        rollouts = [collect_ctde_rollout(
            root, behavior, critic, tokenizer, patch_radius, rollout_horizon,
            stall_threshold, plan_interval, cfg.get("reward", {}),
            float(cfg.get("reward_scale", 0.1)), gamma, gae_lambda, device,
        ) for root in chosen_roots]
        batch = _stack_rollouts(rollouts, device)
        sample_count = len(batch["actions"])

        # The supervised actor contains dropout in its coordination head.
        # Keep it disabled during PPO just as it was for behavior collection;
        # eval mode does not disable gradients.
        actor.eval(); critic.train()
        actor_losses = []; value_losses = []; entropies = []; clip_fractions = []; approx_kls = []
        for _ in range(int(cfg.get("ppo_epochs", 4))):
            order = torch.randperm(sample_count, device=device)
            for start in range(0, sample_count, minibatch_size):
                index = order[start:start + minibatch_size]
                logits = actor(
                    batch["patch"].index_select(0, index),
                    batch["goal"].index_select(0, index),
                    batch["dynamic"].index_select(0, index),
                    batch["distance"].index_select(0, index),
                    hidden=batch["hidden"].index_select(0, index),
                )
                distribution = torch.distributions.Categorical(logits=logits)
                logp = distribution.log_prob(batch["actions"].index_select(0, index))
                old_logp = batch["old_logp"].index_select(0, index)
                advantages = batch["advantages"].index_select(0, index)
                ratio = (logp - old_logp).exp()
                surrogate = torch.minimum(
                    ratio * advantages,
                    ratio.clamp(1.0 - clip, 1.0 + clip) * advantages,
                )
                actor_loss = -surrogate.mean() - entropy_weight * distribution.entropy().mean()
                actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                actor_optimizer.step()

                values = critic(
                    batch["local_state"].index_select(0, index),
                    batch["global_context"].index_select(0, index),
                )
                value_loss = nn.functional.smooth_l1_loss(
                    values, batch["returns"].index_select(0, index),
                )
                critic_optimizer.zero_grad(set_to_none=True)
                (value_weight * value_loss).backward()
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_optimizer.step()

                with torch.no_grad():
                    actor_losses.append(float(actor_loss)); value_losses.append(float(value_loss))
                    entropies.append(float(distribution.entropy().mean()))
                    clip_fractions.append(float(((ratio - 1).abs() > clip).float().mean()))
                    approx_kls.append(float((old_logp - logp).mean()))

        rewards = [transition.reward for rollout in rollouts for transition in rollout.transitions]
        row = {
            "iteration": iteration,
            "samples": sample_count,
            "actor_loss": float(np.mean(actor_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "approx_kl": float(np.mean(approx_kls)),
            "individual_reward_mean": float(np.mean(rewards)),
            "individual_reward_std": float(np.std(rewards)),
            "completion_per_tick": float(sum(x.completions for x in rollouts) / sum(x.ticks for x in rollouts)),
            "progress_per_tick": float(sum(x.progress for x in rollouts) / sum(x.ticks for x in rollouts)),
            "safety_intervention_per_tick": float(sum(x.safety_interventions for x in rollouts) / sum(x.ticks for x in rollouts)),
            "stall_per_tick": float(sum(x.stalls for x in rollouts) / sum(x.ticks for x in rollouts)),
            "mean_goal_age": float(sum(x.mean_goal_age for x in rollouts) / len(rollouts)),
            "mean_token_duration": float(batch["durations"].mean()),
            "agent_counts": [x.num_agents for x in rollouts],
            "iteration_runtime": time.perf_counter() - started,
        }
        metrics.append(row)
        print(json.dumps(row), flush=True)

        early_stopped = False
        if val_every > 0 and iteration % val_every == 0:
            started_val = time.perf_counter()
            validation = validate_ctde_checkpoint(actor, full_config, run_dir, device)
            divergence = measure_policy_divergence(
                actor, sft_reference, roots, tokenizer, patch_radius, plan_interval,
                stall_threshold, device,
                horizon=int(cfg.get("val_divergence_horizon", 64)),
                sample_size=int(cfg.get("val_divergence_roots", 4)),
                seed=seed,
            )
            divergence_best = None
            if best_checkpoint.exists():
                best_reference = load_dynamic_policy(str(best_checkpoint), device)
                divergence_best = measure_policy_divergence(
                    actor, best_reference, roots, tokenizer, patch_radius, plan_interval,
                    stall_threshold, device,
                    horizon=int(cfg.get("val_divergence_horizon", 64)),
                    sample_size=int(cfg.get("val_divergence_roots", 4)),
                    seed=seed,
                )
            improved, patience, early_stopped = _checkpoint_decision(
                best_val_throughput, validation["throughput"], patience, val_patience,
            )
            row.update({
                "val_throughput": validation["throughput"],
                "val_runtime": validation["runtime"],
                "val_episodes": validation["episodes"],
                "val_by_agents": validation["by_agents"],
                "val_interruptions": validation["interruptions"],
                "val_pibt_failures": validation["pibt_failures"],
                "val_best_throughput": (
                    validation["throughput"] if improved else best_val_throughput
                ),
                "val_best_iteration": iteration if improved else best_iteration,
                "val_patience_used": patience,
                "val_early_stopped": early_stopped,
                "sft_token_disagreement": divergence["disagreement"],
                "sft_policy_kl": divergence["kl"],
                "sft_compare_decisions": divergence["decisions"],
                "best_token_disagreement": None if divergence_best is None else divergence_best["disagreement"],
                "best_policy_kl": None if divergence_best is None else divergence_best["kl"],
                "validation_runtime": time.perf_counter() - started_val,
            })
            if improved:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(actor.checkpoint(), best_checkpoint)
                torch.save(critic.checkpoint(), best_critic_path)
                best_val_throughput = validation["throughput"]
                best_iteration = iteration
                best_snapshot = copy.deepcopy({
                    "iteration": iteration,
                    "throughput": best_val_throughput,
                    "patience": patience,
                    "actor_state": actor.state_dict(),
                    "critic_state": critic.state_dict(),
                    "actor_optimizer": actor_optimizer.state_dict(),
                    "critic_optimizer": critic_optimizer.state_dict(),
                })
            validation_history.append({key: row[key] for key in (
                "iteration", "val_throughput", "val_runtime", "val_by_agents",
                "val_interruptions", "val_pibt_failures", "val_best_throughput",
                "val_best_iteration", "val_patience_used",
                "sft_token_disagreement", "sft_policy_kl", "sft_compare_decisions",
                "best_token_disagreement", "best_policy_kl",
            )})
            validation_history[-1]["rows"] = validation["rows"]
            validation_path.parent.mkdir(parents=True, exist_ok=True)
            validation_path.write_text(json.dumps(
                {"config": cfg, "rounds": validation_history}, indent=2,
            ), encoding="utf-8")
            if early_stopped:
                print(json.dumps({
                    "early_stopped": True,
                    "iteration": iteration,
                    "best_iteration": best_iteration,
                    "best_val_throughput": best_val_throughput,
                }), flush=True)
                break

        save_every = int(cfg.get("save_every", 10))
        if save_every > 0 and iteration % save_every == 0:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(actor.checkpoint(), checkpoint.with_name(f"{checkpoint.stem}_iter{iteration:04d}.pt"))
            torch.save({
                "iteration": iteration,
                "actor_state": actor.state_dict(),
                "critic_state": critic.state_dict(),
                "actor_optimizer": actor_optimizer.state_dict(),
                "critic_optimizer": critic_optimizer.state_dict(),
                "metrics": metrics,
                "best": best_snapshot,
            }, training_checkpoint)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor.checkpoint(), checkpoint)
    torch.save(critic.checkpoint(), checkpoint.with_name("critic_event_prefix_ctde.pt"))
    if best_snapshot is not None and best_checkpoint.exists():
        # Checkpoint selection: the canonical final files carry the
        # best-validation actor, not the last training iteration, so the
        # standard evaluate command measures the selected policy.
        shutil.copy2(best_checkpoint, checkpoint)
        shutil.copy2(best_critic_path, checkpoint.with_name("critic_event_prefix_ctde.pt"))
    val_path = run_dir / "models" / "policy_event_prefix_ctde_val.pt"
    val_path.unlink(missing_ok=True)
    final_iteration = int(metrics[-1]["iteration"]) if metrics else 0
    torch.save({
        "iteration": final_iteration,
        "actor_state": actor.state_dict(),
        "critic_state": critic.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
        "metrics": metrics,
        "best": best_snapshot,
    }, training_checkpoint)
    result = {
        "config": cfg,
        "iterations": metrics,
        "checkpoint": str(checkpoint),
        "best_checkpoint": str(best_checkpoint) if best_snapshot is not None else None,
        "best_iteration": best_iteration if best_snapshot is not None else None,
        "early_stopped": bool(metrics and metrics[-1].get("val_early_stopped", False)),
        "validation_rounds": validation_history,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
