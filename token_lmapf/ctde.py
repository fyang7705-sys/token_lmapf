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


def _individual_tick_rewards(stats, reward_weights: dict) -> np.ndarray:
    return (
        float(reward_weights.get("completion", 8.0)) * stats.per_agent_completion
        + float(reward_weights.get("progress", 0.25)) * stats.per_agent_progress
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
) -> tuple[Path, dict]:
    """Train a decentralized token actor with an individual-return centralized critic."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    actor = load_dynamic_policy(str(policy_path), device)
    critic = CentralizedIndividualCritic(
        actor.config.hidden_dim, int(cfg.get("critic_hidden_dim", 256)),
    ).to(device)
    roots = _load_ctde_roots(data_dir, cfg)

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
    training_checkpoint = run_dir / "models" / "ctde_training.pt"
    metrics_path = run_dir / "metrics" / "ctde.json"
    metrics: list[dict] = []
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
            "mean_token_duration": float(batch["durations"].mean()),
            "agent_counts": [x.num_agents for x in rollouts],
            "iteration_runtime": time.perf_counter() - started,
        }
        metrics.append(row)
        print(json.dumps(row), flush=True)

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
            }, training_checkpoint)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor.checkpoint(), checkpoint)
    torch.save(critic.checkpoint(), checkpoint.with_name("critic_event_prefix_ctde.pt"))
    final_iteration = int(metrics[-1]["iteration"]) if metrics else 0
    torch.save({
        "iteration": final_iteration,
        "actor_state": actor.state_dict(),
        "critic_state": critic.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
        "metrics": metrics,
    }, training_checkpoint)
    result = {"config": cfg, "iterations": metrics, "checkpoint": str(checkpoint)}
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return checkpoint, result
