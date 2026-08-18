"""Individual-reward CTDE training for the recurrent token policy.

The actor is decentralized and consumes exactly the observations used online.
An agent-specific centralized critic pools all actor states, but every return
and advantage is computed exclusively from that agent's own reward stream.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
from torch.nn import functional as F

from .constants import ACTION_TO_DELTA, WAIT
from .dynamic_models import DynamicDualVQVAE, RecurrentDualTokenPolicy, load_dynamic_policy
from .grpo import (
    ExecutorSnapshot,
    TrainingRoot,
    _append_running_steps,
    _decision_agents,
    _finalize,
    _issue_codes,
    _load_training_roots,
    _policy_inputs,
    _reconstruct_behavior_root,
    _safe_executor_tick,
    _stop_completed,
    _valid_atomic_action,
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


class LowLevelCritic(nn.Module):
    """Tick-level value V_L(s, z): continuation value of executing token code z
    from GRU state s. Decentralized and conditioned on the decoder's own
    conditioning, so the low-level PPO gets tick-level TD/GAE advantages
    (A_t = r_t + γ V_L(s_{t+1}, z) − V_L(s_t, z)) independent of the
    option-level critic — the high-level sees one option transition per token,
    the decoder sees one transition per decoded atom.
    """

    def __init__(self, state_dim: int, code_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.code_dim = int(code_dim)
        self.hidden_dim = int(hidden_dim)
        self.network = nn.Sequential(
            nn.LayerNorm(state_dim + code_dim),
            nn.Linear(state_dim + code_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states: torch.Tensor, code_embeddings: torch.Tensor) -> torch.Tensor:
        if states.ndim != 2 or code_embeddings.ndim != 2 or len(states) != len(code_embeddings):
            raise ValueError("V_L inputs must be [N, hidden] and [N, code]")
        return self.network(torch.cat((states, code_embeddings), -1)).squeeze(-1)

    def checkpoint(self) -> dict:
        return {
            "state_dim": self.state_dim,
            "code_dim": self.code_dim,
            "hidden_dim": self.hidden_dim,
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
    # Per-tick stop-head supervision for the token's lifetime (RL-trained
    # termination policy): the GRU state of each running tick, whether the
    # stop decision fired on it, and the old Bernoulli log-probability of
    # that decision. All ticks share the token's GAE advantage.
    stop_states: list = None
    stop_triggered: list = None
    stop_old_logps: list = None
    # Full-joint log-probability vector (over all codes) of the supervised
    # reference policy at decision time. KL anchoring against the SFT
    # distribution prevents the 200-iteration drift observed without it
    # (offline top-1 dropped 0.60 -> 0.39, entropy 1.53 -> 1.89).
    sft_logp: torch.Tensor | None = None
    # Joint decoder RL: one entry per decoded tick (first atom + appended
    # atoms), in chronological order. Each entry stores the full conditioning
    # (frame = cat(patch, dynamic, distance) [4,H,W], GRU state [H]), the
    # sampled action and its old log-probability, so the PPO update can
    # recompute gradients through the decoder with the current parameters.
    decode_frames: list = None
    decode_states: list = None
    decode_actions: list = None
    decode_old_logps: list = None
    # Tick-level (low-level) RL: the per-tick reward of each decoded atom and
    # the GRU state of the following tick (the world after that atom's
    # execution). The low-level PPO computes tick-level TD/GAE against a
    # low-level critic V_L(s, z) instead of sharing the token-level option
    # advantage — option and decoder credit stay separated.
    decode_rewards: list = None
    decode_next_states: list = None
    # Per-atom diagnostic: whether a safety intervention fired on that tick
    # (0/1 per decoded atom, parallel to decode_rewards). Not part of the
    # loss — the safety penalty is already inside decode_rewards — but it
    # tracks whether decoder adaptation increases interventions (phase-3
    # keep criterion) without re-simulating the episode.
    decode_safety: list = None

    def __post_init__(self) -> None:
        if self.stop_states is None:
            self.stop_states = []
        if self.stop_triggered is None:
            self.stop_triggered = []
        if self.stop_old_logps is None:
            self.stop_old_logps = []
        if self.decode_frames is None:
            self.decode_frames = []
        if self.decode_states is None:
            self.decode_states = []
        if self.decode_actions is None:
            self.decode_actions = []
        if self.decode_old_logps is None:
            self.decode_old_logps = []
        if self.decode_rewards is None:
            self.decode_rewards = []
        if self.decode_next_states is None:
            self.decode_next_states = []
        if self.decode_safety is None:
            self.decode_safety = []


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
            # Time-consistent semi-Markov trace: with d ticks inside the
            # option, both gamma AND lambda decay over the whole span
            # (A_j = delta_j + (gamma*lambda)^d_j * A_{j+1}), matching the
            # SMDP GAE used in phase-1 spec.
            trace_discount = (gamma * gae_lambda) ** max(1, transition.duration)
            delta = transition.reward + discount * next_value - transition.value
            transition.advantage = delta + trace_discount * next_advantage
            transition.return_ = transition.advantage + transition.value
            next_value = transition.value
            next_advantage = transition.advantage


@torch.no_grad()
def _decode_code_embeddings(batch: dict[str, torch.Tensor], tokenizer: DynamicDualVQVAE) -> torch.Tensor:
    """Frozen-codebook conditioning of each decode atom's parent code, for V_L(s, z)."""
    gc, cc = tokenizer.split_codes(batch["actions"].index_select(0, batch["decode_tokens"]))
    return torch.cat((tokenizer.geometry_codebook(gc), tokenizer.coordination_codebook(cc)), -1)


@torch.no_grad()
def _tick_level_gae(
    batch: dict[str, torch.Tensor],
    tokenizer: DynamicDualVQVAE,
    low_critic: LowLevelCritic,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized per-token tick-level GAE for the low-level (decoder) PPO.

    Every decoded atom is one transition (A_t = r_t + γ V_L(s_{t+1}, z)
    − V_L(s_t, z)). The trace accumulates within each token's consecutive
    atom group and stops at token boundaries: the option-level PPO already
    credits the code with the semi-Markov advantage, so the decoder's credit
    must not bleed across tokens. Returns (values, normalized advantages).
    """
    device = batch["decode_rewards"].device
    code_embeddings = _decode_code_embeddings(batch, tokenizer)
    values = low_critic(batch["decode_states"], code_embeddings)
    next_values = low_critic(batch["decode_next_states"], code_embeddings)
    deltas = batch["decode_rewards"] + gamma * next_values - values
    trace = gamma * gae_lambda
    decode_tokens = batch["decode_tokens"]
    changed = decode_tokens[1:] != decode_tokens[:-1]
    group_ids = torch.zeros(len(decode_tokens), dtype=torch.long, device=device)
    group_ids[1:] = torch.cumsum(changed.long(), 0)
    idx = torch.arange(len(decode_tokens), device=device)
    # same_as_next[i] = atom i and i+1 belong to the same token (changed[i]
    # is the boundary *between* i and i+1; the trailing True forces the last
    # atom to its own index, which in_group then masks out).
    same_as_next = ~torch.cat((changed, changed.new_tensor([True])))
    next_in_group = torch.where(
        same_as_next, (idx + 1).clamp(max=len(decode_tokens) - 1), idx,
    )
    in_group = (next_in_group != idx).to(deltas.dtype)
    # GAE within each group: A_i = sum_k trace^k * delta_{i+k} (the trace
    # stops at token boundaries). Propagate the *delta* forward with a
    # growing trace power; accumulating advantages into themselves would
    # double-count intermediate deltas.
    advantages = deltas.clone()
    prop = deltas.clone()
    power = 1.0
    for _ in range(int(torch.bincount(group_ids).max()) - 1):
        prop = prop.index_select(0, next_in_group) * in_group
        power *= trace
        advantages = advantages + power * prop
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    return values, advantages


def _mask_static_invalid(
    snapshot: ExecutorSnapshot, agent: int, logits: torch.Tensor,
) -> torch.Tensor:
    """Zero statically impossible actions before sampling (off-grid / walls).

    Occupancy is deliberately NOT masked: the PIBT executor resolves dynamic
    conflicts, and the decoder must learn to navigate around them. Sampling
    from the renormalized masked distribution makes log-probabilities reflect
    the feasible action set, so PPO credit never flows through impossible
    actions. WAIT always survives (in-place).
    """
    masked = logits.clone()
    for action in ACTION_TO_DELTA:
        if not _valid_atomic_action(snapshot, agent, action):
            masked[action] = -float("inf")
    return masked


@torch.no_grad()
def _sample_first_atoms(
    snapshot: ExecutorSnapshot, agents: list[int], codes: torch.Tensor,
    tokenizer: DynamicDualVQVAE, batch: dict[str, torch.Tensor], summaries: torch.Tensor,
) -> dict[int, tuple[int, float]]:
    """Sample the first atom of each fresh code; returns {agent: (action, logp)}.

    Sampling variant of ``_issue_codes`` for joint code+decoder PPO. Every
    sampled atom is returned — valid or not — so the update can assign the
    token's advantage to it; invalid atoms are simply not committed (the PIBT
    executor carries the agent), identical to the argmax path.
    """
    gc, cc = tokenizer.split_codes(codes)
    logits = tokenizer.decode_step(
        batch["patch"], batch["distance"],
        tokenizer.geometry_codebook(gc), tokenizer.coordination_codebook(cc),
        dynamic=batch["dynamic"], recurrent_context=summaries,
    )
    masked = torch.stack(
        [_mask_static_invalid(snapshot, agent, logits[row])
         for row, agent in enumerate(agents)],
    )
    distribution = torch.distributions.Categorical(logits=masked)
    actions = distribution.sample()
    log_probs = distribution.log_prob(actions)
    sampled: dict[int, tuple[int, float]] = {}
    for row, agent in enumerate(agents):
        action = int(actions[row])
        sampled[agent] = (action, float(log_probs[row]))
        if not _valid_atomic_action(snapshot, agent, action):
            continue  # idle this tick; the PIBT executor carries it
        snapshot.active_actions[agent] = (action,)
        snapshot.active_codes[agent] = int(codes[row])
        snapshot.active_starts[agent] = snapshot.world._distance(agent, snapshot.world.positions[agent])
        snapshot.cursors[agent] = 0
    return sampled


@torch.no_grad()
def _sample_running_steps(
    snapshot: ExecutorSnapshot, agents: list[int], tokenizer: DynamicDualVQVAE,
    batch: dict[str, torch.Tensor], states: torch.Tensor,
) -> dict[int, tuple[int, float]]:
    """Sample one appended atom per running token; returns {agent: (action, logp)}.

    Sampling variant of ``_append_running_steps``: every sampled atom is
    returned (valid or not) for PPO recording; invalid atoms finalize the
    token exactly as in the argmax path.
    """
    running = [
        agent for agent in agents
        if snapshot.active_actions[agent] is not None
        and snapshot.cursors[agent] >= len(snapshot.active_actions[agent])
    ]
    sampled: dict[int, tuple[int, float]] = {}
    if not running:
        return sampled
    rows = torch.as_tensor(running, dtype=torch.long, device=states.device)
    codes = torch.as_tensor(
        [snapshot.active_codes[agent] for agent in running],
        dtype=torch.long, device=states.device,
    )
    gc, cc = tokenizer.split_codes(codes)
    logits = tokenizer.decode_step(
        batch["patch"].index_select(0, rows),
        batch["distance"].index_select(0, rows),
        tokenizer.geometry_codebook(gc), tokenizer.coordination_codebook(cc),
        dynamic=batch["dynamic"].index_select(0, rows),
        recurrent_context=states.index_select(0, rows),
    )
    masked = torch.stack(
        [_mask_static_invalid(snapshot, agent, logits[row])
         for row, agent in enumerate(running)],
    )
    distribution = torch.distributions.Categorical(logits=masked)
    actions = distribution.sample()
    log_probs = distribution.log_prob(actions)
    for row, agent in enumerate(running):
        action = int(actions[row])
        sampled[agent] = (action, float(log_probs[row]))
        if not _valid_atomic_action(snapshot, agent, action):
            _finalize(snapshot, agent, "interrupted", tokenizer.config.max_len)
            continue
        snapshot.active_actions[agent] = snapshot.active_actions[agent] + (action,)
    return sampled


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
    stop_threshold: float = 0.5,
    decide_cost: float = 0.01,
    decoder_rl: bool = False,
    sft_reference: RecurrentDualTokenPolicy | None = None,
) -> CTDERollout:
    snapshot = _reconstruct_behavior_root(
        root, actor, tokenizer, radius, plan_interval, device, stop_threshold=stop_threshold,
    )
    count = len(snapshot.world.positions)
    sequences: list[list[DecisionTransition]] = [[] for _ in range(count)]
    pending: list[DecisionTransition | None] = [None] * count
    totals = np.zeros(4, dtype=np.float64)
    totals_goal_age = 0.0

    for _ in range(horizon):
        agents = list(range(count))
        batch = _policy_inputs(snapshot, agents, radius, device)
        hidden_before = snapshot.recurrent_hidden
        if hidden_before is None:
            hidden_before = torch.zeros(
                count, actor.config.hidden_dim, dtype=batch["goal"].dtype, device=device,
            )
        logits, states, stop_logits = actor(
            batch["patch"], batch["goal"], batch["dynamic"], batch["distance"],
            hidden=hidden_before, return_state=True,
        )
        snapshot.recurrent_hidden = states.detach()
        # Tick-level bookkeeping: this tick's state is the "next state" of
        # every pending token's last decoded atom (the world has moved on
        # from that atom's execution), giving the low-level PPO its
        # bootstrap V_L(s_{t+1}, z).
        for agent, transition in enumerate(pending):
            if transition is not None and len(transition.decode_next_states) < len(transition.decode_actions):
                transition.decode_next_states.append(states[agent].detach().cpu())
        # Stepwise semantics: the stop head ends running tokens on this tick's
        # states, then idle agents decide immediately (no plan boundary), and
        # surviving running tokens get one decoded atom appended.
        stopped = _stop_completed(snapshot, stop_logits, stop_threshold, tokenizer.config.max_len)
        # Record this tick's stop decision for every running token so the RL
        # update can optimize the termination policy (token-level advantage).
        # The stop decision fires BEFORE the token ends, so this tick belongs
        # to the pending token; the new token issued below starts recording
        # next tick.
        stopped_set = set(stopped)
        for agent, transition in enumerate(pending):
            if transition is not None:
                logit = float(stop_logits[agent].detach())
                triggered = agent in stopped_set
                transition.stop_states.append(states[agent].detach().cpu())
                transition.stop_triggered.append(triggered)
                # Numerically stable log-prob directly from the logit: once
                # the head saturates, sigmoid(logit) is exactly 0.0/1.0 and
                # math.log(0.0) raises a domain error (observed at iter 63).
                logp = float(F.logsigmoid(torch.tensor(logit if triggered else -logit)))
                transition.stop_old_logps.append(logp)
        decisions = _decision_agents(snapshot, tokenizer.config.max_len, plan_interval)
        active = torch.as_tensor(
            [not exhausted for exhausted in snapshot.world.exhausted], dtype=torch.bool, device=device,
        )
        values, contexts = critic.values(states.detach(), active)

        decoded_this_tick: set[int] = set()
        if decisions:
            rows = torch.as_tensor(decisions, dtype=torch.long, device=device)
            decision_logits = logits.index_select(0, rows)
            distribution = torch.distributions.Categorical(logits=decision_logits)
            codes = distribution.sample()
            log_probs = distribution.log_prob(codes)
            decision_batch = {name: value.index_select(0, rows) for name, value in batch.items()}
            sft_logp = None
            if sft_reference is not None:
                # The reference joint is already a normalized log-probability
                # distribution (sum of per-head log_softmax), so it anchors
                # the KL penalty directly without re-normalization.
                sft_logp = sft_reference(
                    decision_batch["patch"], decision_batch["goal"], decision_batch["dynamic"],
                    decision_batch["distance"], hidden=hidden_before.index_select(0, rows),
                )
            row_of = {agent: row for row, agent in enumerate(decisions)}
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
                if sft_logp is not None:
                    transition.sft_logp = sft_logp[row].detach().cpu()
                sequences[agent].append(transition)
                pending[agent] = transition
            if decoder_rl:
                # Sample the first atom and record its conditioning so the
                # joint PPO update can train the decoder with the token's
                # advantage. The frame is cat(patch, dynamic, distance).
                first = _sample_first_atoms(
                    snapshot, decisions, codes, tokenizer, decision_batch,
                    states.index_select(0, rows),
                )
                for agent, (action, logp) in first.items():
                    row = row_of[agent]
                    pending[agent].decode_frames.append(
                        torch.cat((
                            decision_batch["patch"][row], decision_batch["dynamic"][row],
                            decision_batch["distance"][row],
                        ), 0).detach().cpu(),
                    )
                    pending[agent].decode_states.append(states[agent].detach().cpu())
                    pending[agent].decode_actions.append(action)
                    pending[agent].decode_old_logps.append(logp)
                    decoded_this_tick.add(agent)
            else:
                _issue_codes(
                    snapshot, decisions, codes, tokenizer, decision_batch, states.index_select(0, rows),
                )
        if decoder_rl:
            appended = _sample_running_steps(snapshot, agents, tokenizer, batch, states)
            for agent, (action, logp) in appended.items():
                transition = pending[agent]
                if transition is None:
                    # The token predates the rollout window (restored by
                    # _reconstruct_behavior_root); its atoms execute but have
                    # no transition in this rollout, like the stop records.
                    continue
                transition.decode_frames.append(
                    torch.cat((
                        batch["patch"][agent], batch["dynamic"][agent],
                        batch["distance"][agent],
                    ), 0).detach().cpu(),
                )
                transition.decode_states.append(states[agent].detach().cpu())
                transition.decode_actions.append(action)
                transition.decode_old_logps.append(logp)
                decoded_this_tick.add(agent)
        else:
            _append_running_steps(snapshot, agents, tokenizer, batch, states)

        proposed = [
            WAIT if actions is None or snapshot.cursors[agent] >= len(actions)
            else actions[snapshot.cursors[agent]]
            for agent, actions in enumerate(snapshot.active_actions)
        ]
        stats = _safe_executor_tick(snapshot, proposed, tokenizer.config.max_len, stall_threshold)
        rewards = reward_scale * _individual_tick_rewards(stats, reward_weights)
        decision_set = set(decisions) if decide_cost else set()
        for agent, transition in enumerate(pending):
            if transition is not None:
                # High-level option return accumulates tick rewards with
                # per-tick discount: R_j^H = sum_i gamma^i * r_{t_j+i}.
                tick_reward = float(rewards[agent])
                if agent in decision_set:
                    # Decision cost: re-deciding is not free. Without it the
                    # terminal policy collapses to per-tick decisions
                    # (token_policy_mean_length -> ~2, throughput halved).
                    # It is a high-level charge for choosing a new token:
                    # the decoder does not decide when tokens are issued, so
                    # the cost never enters the tick-level reward below.
                    tick_reward -= decide_cost
                transition.reward += (gamma ** transition.duration) * tick_reward
                transition.duration += 1
                if agent in decoded_this_tick:
                    transition.decode_rewards.append(float(rewards[agent]))
                    transition.decode_safety.append(
                        float(stats.per_agent_safety_intervention[agent]),
                    )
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
    # Entries decoded on the final tick never saw a following tick; their
    # next state is the final forward's state.
    for agent, transition in enumerate(pending):
        if transition is not None:
            while len(transition.decode_next_states) < len(transition.decode_actions):
                transition.decode_next_states.append(final_states[agent].detach().cpu())
            if len(transition.decode_rewards) != len(transition.decode_actions):
                raise RuntimeError("decode reward/action alignment broken for agent %d" % agent)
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
    # Flatten per-tick stop supervision across tokens. Every tick of a token
    # shares the token's (already normalized) advantage, so the termination
    # policy learns "this token turned out good -> keep it running / stop
    # where it stopped" against the same baseline as the code distribution.
    stop_states: list[torch.Tensor] = []
    stop_triggered: list[bool] = []
    stop_old_logps: list[float] = []
    stop_advantages: list[float] = []
    for index, item in enumerate(transitions):
        for tick in range(len(item.stop_states)):
            stop_states.append(item.stop_states[tick])
            stop_triggered.append(item.stop_triggered[tick])
            stop_old_logps.append(item.stop_old_logps[tick])
            stop_advantages.append(float(batch["advantages"][index]))
    if stop_states:
        batch["stop_states"] = torch.stack(stop_states).to(device)
        batch["stop_triggered"] = torch.as_tensor(
            stop_triggered, dtype=torch.bool, device=device,
        )
        batch["stop_old_logps"] = torch.as_tensor(
            stop_old_logps, dtype=torch.float32, device=device,
        )
        batch["stop_advantages"] = torch.as_tensor(
            stop_advantages, dtype=torch.float32, device=device,
        )
    # Joint decoder RL: one decode batch entry per decoded atom (first atoms
    # and appended atoms, in chronological order). decode_tokens maps each
    # entry back to its parent transition, whose normalized advantage is
    # shared by the joint PPO ratio and whose code re-derives the geometry
    # and coordination conditioning for the decoder recomputation.
    if any(item.decode_actions for item in transitions):
        decode_frames: list[torch.Tensor] = []
        decode_states: list[torch.Tensor] = []
        decode_actions: list[int] = []
        decode_old_logps: list[float] = []
        decode_rewards: list[float] = []
        decode_next_states: list[torch.Tensor] = []
        decode_tokens: list[int] = []
        for index, item in enumerate(transitions):
            for tick in range(len(item.decode_actions)):
                decode_frames.append(item.decode_frames[tick])
                decode_states.append(item.decode_states[tick])
                decode_actions.append(item.decode_actions[tick])
                decode_old_logps.append(item.decode_old_logps[tick])
                decode_rewards.append(item.decode_rewards[tick])
                decode_next_states.append(item.decode_next_states[tick])
                decode_tokens.append(index)
        batch["decode_frames"] = torch.stack(decode_frames).to(device)
        batch["decode_states"] = torch.stack(decode_states).to(device)
        batch["decode_actions"] = torch.as_tensor(decode_actions, dtype=torch.long, device=device)
        batch["decode_old_logps"] = torch.as_tensor(decode_old_logps, dtype=torch.float32, device=device)
        batch["decode_rewards"] = torch.as_tensor(decode_rewards, dtype=torch.float32, device=device)
        batch["decode_next_states"] = torch.stack(decode_next_states).to(device)
        batch["decode_tokens"] = torch.as_tensor(decode_tokens, dtype=torch.long, device=device)
    if any(item.sft_logp is not None for item in transitions):
        batch["sft_logp"] = torch.stack([item.sft_logp for item in transitions]).to(device)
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
    stop_threshold: float = 0.5,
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
        snapshot = _reconstruct_behavior_root(
            root, actor, tokenizer, radius, plan_interval, device, stop_threshold=stop_threshold,
        )
        count = len(snapshot.world.positions)
        for _ in range(horizon):
            batch = _policy_inputs(snapshot, list(range(count)), radius, device)
            hidden = snapshot.recurrent_hidden
            if hidden is None:
                hidden = torch.zeros(count, actor.config.hidden_dim, dtype=batch["goal"].dtype, device=device)
            logits, states, stop_logits = actor(
                batch["patch"], batch["goal"], batch["dynamic"], batch["distance"],
                hidden=hidden, return_state=True,
            )
            snapshot.recurrent_hidden = states.detach()
            _stop_completed(snapshot, stop_logits, stop_threshold, tokenizer.config.max_len)
            decisions = _decision_agents(snapshot, tokenizer.config.max_len, plan_interval)
            if decisions:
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
            _append_running_steps(snapshot, list(range(count)), tokenizer, batch, states)
            proposed = [
                WAIT if actions is None or snapshot.cursors[agent] >= len(actions)
                else actions[snapshot.cursors[agent]]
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

    val_path = run_dir / "models" / "policy_event_ctde_val.pt"
    val_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor.checkpoint(), val_path)
    benchmark_root = Path(full_config.get("pogema", {}).get("benchmark_root", "pogema-benchmark"))
    create_env_base, Environment, registry = _load_benchmark(benchmark_root)
    inference = full_config.get("evaluation", {})
    controller = TokenLMAPFInference(TokenLMAPFConfig(
        name="TokenLMAPF",
        tokenizer_path=str(run_dir / "models" / "tokenizer_event.pt"),
        policy_path=str(val_path),
        patch_radius=int(full_config["data"]["patch_radius"]),
        inference_threads=int(inference.get("inference_threads", 1)),
        device=str(inference.get("inference_device", device)),
        stop_threshold=float(inference.get("stop_threshold", 0.5)),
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
    # Lazy import inside the trainer (dynamic_training pulls in datasets and
    # geometry helpers); no cycle today, but keep it local to train_ctde.
    from torch.utils.data import DataLoader
    from .dynamic_training import RecurrentContextDataset, SegmentDataset, _tokenizer_step
    actor = load_dynamic_policy(str(policy_path), device)
    critic = CentralizedIndividualCritic(
        actor.config.hidden_dim, int(cfg.get("critic_hidden_dim", 256)),
    ).to(device)
    roots = _load_ctde_roots(data_dir, cfg)

    val_every = int(cfg.get("val_every", 0))
    val_patience = int(cfg.get("val_patience", 4))
    if val_every > 0 and full_config is None:
        raise ValueError("ctde.val_every > 0 requires the full config (validation scenario split)")
    decoder_rl = bool(cfg.get("decoder_rl", False))
    # Two-level RL scheme (high-level code PPO / low-level decoder PPO split,
    # each with its own ratio and advantage). rl_stage selects who trains:
    #   off            — plain option-level CTDE (decoder frozen)
    #   joint          — legacy joint-ratio code+decoder PPO (control experiment)
    #   decoder_only   — tick-level decoder PPO, policy/stop/codebooks frozen
    #   policy_only    — option-level code PPO, decoder/codebooks frozen
    #   joint_twolevel — both, with two separate ratios and advantages
    rl_stage = str(cfg.get("rl_stage", "joint" if decoder_rl else "off"))
    if rl_stage not in ("off", "joint", "decoder_only", "policy_only", "joint_twolevel"):
        raise ValueError(f"unknown ctde.rl_stage {rl_stage!r} (off|joint|decoder_only|policy_only|joint_twolevel)")
    code_active = rl_stage in ("joint", "policy_only", "joint_twolevel")
    decoder_active = rl_stage in ("joint", "decoder_only", "joint_twolevel")
    train_stop_head = bool(cfg.get("train_stop_head", True))
    kl_policy_weight = float(cfg.get("kl_policy_weight", 0.0))
    kl_decoder_weight = float(cfg.get("kl_decoder_weight", 0.0))
    # Frozen supervised references: the actor and tokenizer were just loaded
    # from their SFT checkpoints, so deep copies taken now are exactly the
    # SFT policy and SFT decoder (KL anchors). The policy anchor is only
    # needed when the code distribution actually trains.
    sft_reference = None
    if (code_active and kl_policy_weight > 0) or val_every > 0:
        sft_reference = copy.deepcopy(actor).eval()
    reference_tokenizer = None
    if decoder_active:
        reference_tokenizer = copy.deepcopy(tokenizer).eval()
        tokenizer.eval()

    backbone = list(actor.shared_context.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    # The stop head participates in RL (termination policy trained with the
    # token-level advantage); only the shared GRU backbone keeps the scaled
    # learning rate so the SFT code distribution is not destabilized.
    heads = [
        parameter for parameter in actor.parameters()
        if id(parameter) not in backbone_ids
    ]
    actor_lr = float(cfg.get("actor_learning_rate", 1e-5))
    actor_optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": actor_lr * float(cfg.get("backbone_lr_scale", 0.1))},
        {"params": heads, "lr": actor_lr},
    ])
    critic_optimizer = torch.optim.AdamW(
        critic.parameters(), lr=float(cfg.get("critic_learning_rate", 3e-4)),
    )
    decoder_optimizer = None
    decoder_param_list: list[nn.Parameter] = []
    if decoder_active:
        # Decoder RL optimizes only the decode side of the tokenizer; the
        # encode side (shared_context GRU, latents, action encoder) stays at
        # its SFT values. The backbone CNN is excluded: it is frozen too
        # (gradients flow but the optimizer never updates it), so the actor's
        # observation encoder is not fought over by the two optimizers.
        if rl_stage == "joint":
            # Legacy joint-ratio control: codebooks participate.
            decoder_modules = [
                tokenizer.memory_projection, tokenizer.code_tokens, tokenizer.context_projection,
                tokenizer.film, tokenizer.decoder_norm, tokenizer.decoder, tokenizer.action_head,
                tokenizer.geometry_codebook, tokenizer.coordination_codebook,
            ]
        else:
            # Two-level scheme: the geometry/coordination codebooks stay
            # frozen at their SFT values, so the code->behavior binding
            # (token semantics) is never optimized away while the decoder
            # adapts to the online state distribution.
            decoder_modules = [
                tokenizer.memory_projection, tokenizer.code_tokens, tokenizer.context_projection,
                tokenizer.film, tokenizer.decoder_norm, tokenizer.decoder, tokenizer.action_head,
            ]
        decoder_param_list = [
            parameter for module in decoder_modules for parameter in module.parameters()
        ]
        decoder_optimizer = torch.optim.AdamW(
            decoder_param_list, lr=float(cfg.get("decoder_lr", 1e-4)),
        )
    low_critic = None
    low_critic_optimizer = None
    if rl_stage in ("decoder_only", "joint_twolevel"):
        code_dim = (
            tokenizer.config.geometry_embedding_dim + tokenizer.config.coordination_embedding_dim
        )
        low_critic = LowLevelCritic(
            actor.config.hidden_dim, code_dim,
            int(cfg.get("low_critic_hidden_dim", 128)),
        ).to(device)
        low_critic_optimizer = torch.optim.AdamW(
            low_critic.parameters(), lr=float(cfg.get("low_critic_learning_rate", 3e-4)),
        )
    # SFT replay: a small stream of expert segments whose full supervised
    # tokenizer loss (reconstruction + margin + cycle...) is mixed into the
    # decoder optimizer, keeping the token semantics alive while RL adapts
    # the decoder to the online state distribution.
    recon_loader = None
    recon_weight = float(cfg.get("recon_weight", 0.0))
    if recon_weight > 0 and rl_stage in ("decoder_only", "joint_twolevel"):
        if full_config is None:
            raise ValueError("ctde.recon_weight > 0 requires the full config (tokenizer data settings)")
        tokenizer_cfg = full_config.get("tokenizer", {})
        data_cfg = full_config.get("data", {})
        segments = SegmentDataset(
            data_dir / f"segments_event_train.jsonl", int(data_cfg.get("max_segment_len", 8)),
        )
        dataset = RecurrentContextDataset(
            segments, int(tokenizer_cfg.get("burn_in", 4)), int(tokenizer_cfg.get("recurrence", 8)),
        )
        recon_loader = DataLoader(
            dataset, batch_size=int(cfg.get("recon_batch_size", 64)),
            shuffle=True, num_workers=0, drop_last=True,
        )
    checkpoint = run_dir / "models" / "policy_event_ctde.pt"
    best_checkpoint = run_dir / "models" / "policy_event_ctde_best.pt"
    best_critic_path = run_dir / "models" / "critic_event_ctde_best.pt"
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
        if decoder_optimizer is not None:
            if state.get("tokenizer_state") is not None:
                tokenizer.load_state_dict(state["tokenizer_state"])
            if state.get("decoder_optimizer") is not None:
                decoder_optimizer.load_state_dict(state["decoder_optimizer"])
                decoder_optimizer.param_groups[0]["lr"] = float(cfg.get("decoder_lr", 1e-4))
        if low_critic is not None:
            if state.get("low_critic_state") is not None:
                low_critic.load_state_dict(state["low_critic_state"])
            if state.get("low_critic_optimizer") is not None:
                low_critic_optimizer.load_state_dict(state["low_critic_optimizer"])
                low_critic_optimizer.param_groups[0]["lr"] = float(cfg.get("low_critic_learning_rate", 3e-4))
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
    stop_threshold = float(cfg.get("stop_threshold", 0.5))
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
            stop_threshold=stop_threshold,
            decide_cost=float(cfg.get("decision_cost", 0.01)),
            decoder_rl=decoder_active, sft_reference=sft_reference,
        ) for root in chosen_roots]
        batch = _stack_rollouts(rollouts, device)
        sample_count = len(batch["actions"])

        # The supervised actor contains dropout in its coordination head.
        # Keep it disabled during PPO just as it was for behavior collection;
        # eval mode does not disable gradients.
        actor.eval(); critic.train()
        actor_losses = []; value_losses = []; entropies = []; clip_fractions = []; approx_kls = []
        stop_losses = []
        policy_kls = []; decoder_kls = []; decoder_samples = 0
        tick_advs = []; low_critic_losses = []; recon_losses = []
        stop_count = int(batch.get("stop_states", torch.empty(0)).shape[0])
        decode_count = int(batch.get("decode_tokens", torch.empty(0)).shape[0])
        patch_channels = batch["patch"].shape[1]
        # Option-level PPO over decision transitions (the code distribution).
        # In decoder_only the frozen SFT policy drives the rollouts, so this
        # loop does not run and only the low-level PPO below updates.
        for _ in range(int(cfg.get("ppo_epochs", 4)) if code_active else 0):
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
                # Joint ratio: exp((new-old) code logp + sum over this token's
                # decoded atoms of (new-old) decoder logp). The decoder part
                # is recomputed with the current tokenizer parameters under
                # the stored conditioning, so the token's advantage reaches
                # both the code distribution and the decoding behavior.
                joint_diff = logp - old_logp
                decoder_kl = None
                if rl_stage == "joint" and decode_count:
                    present = torch.zeros(sample_count, dtype=torch.bool, device=device)
                    present[index] = True
                    dec_mask = present[batch["decode_tokens"]]
                    if bool(dec_mask.any()):
                        decoder_samples += int(dec_mask.sum())
                        dec_parent = batch["actions"][batch["decode_tokens"][dec_mask]]
                        gc, cc = tokenizer.split_codes(dec_parent)
                        frame = batch["decode_frames"][dec_mask]
                        dec_logits = tokenizer.decode_step(
                            patch=frame[:, :patch_channels],
                            distance=frame[:, 2 * patch_channels:],
                            geometry=tokenizer.geometry_codebook(gc),
                            coordination=tokenizer.coordination_codebook(cc),
                            dynamic=frame[:, patch_channels:2 * patch_channels],
                            recurrent_context=batch["decode_states"][dec_mask],
                        )
                        dec_dist = torch.distributions.Categorical(logits=dec_logits)
                        dec_logp = dec_dist.log_prob(batch["decode_actions"][dec_mask])
                        dec_diff = dec_logp - batch["decode_old_logps"][dec_mask]
                        position_of = torch.full((sample_count,), -1, dtype=torch.long, device=device)
                        position_of[index] = torch.arange(len(index), device=device)
                        joint_diff.scatter_add_(
                            0, position_of[batch["decode_tokens"][dec_mask]], dec_diff,
                        )
                        if kl_decoder_weight > 0:
                            # KL(actor-decoder || SFT decoder): the reference
                            # tokenizer is a frozen copy, so this anchors the
                            # decoded distribution against codebook drift
                            # while the reward steers it.
                            with torch.no_grad():
                                ref_gc, ref_cc = reference_tokenizer.split_codes(dec_parent)
                                ref_logits = reference_tokenizer.decode_step(
                                    patch=frame[:, :patch_channels],
                                    distance=frame[:, 2 * patch_channels:],
                                    geometry=reference_tokenizer.geometry_codebook(ref_gc),
                                    coordination=reference_tokenizer.coordination_codebook(ref_cc),
                                    dynamic=frame[:, patch_channels:2 * patch_channels],
                                    recurrent_context=batch["decode_states"][dec_mask],
                                )
                            decoder_kl = (
                                dec_dist.probs
                                * (dec_dist.logits.log_softmax(-1) - ref_logits.log_softmax(-1))
                            ).sum(-1).mean()
                ratio = joint_diff.exp()
                surrogate = torch.minimum(
                    ratio * advantages,
                    ratio.clamp(1.0 - clip, 1.0 + clip) * advantages,
                )
                actor_loss = -surrogate.mean() - entropy_weight * distribution.entropy().mean()
                policy_kl = None
                if kl_policy_weight > 0 and "sft_logp" in batch:
                    policy_kl = (
                        distribution.probs
                        * (distribution.logits.log_softmax(-1) - batch["sft_logp"].index_select(0, index))
                    ).sum(-1).mean()
                    actor_loss = actor_loss + kl_policy_weight * policy_kl
                if decoder_kl is not None:
                    actor_loss = actor_loss + kl_decoder_weight * decoder_kl
                actor_optimizer.zero_grad(set_to_none=True)
                if rl_stage == "joint":
                    decoder_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                if rl_stage == "joint":
                    nn.utils.clip_grad_norm_(decoder_param_list, max_grad_norm)
                actor_optimizer.step()
                if rl_stage == "joint":
                    decoder_optimizer.step()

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
                    if policy_kl is not None:
                        policy_kls.append(float(policy_kl))
                    if decoder_kl is not None:
                        decoder_kls.append(float(decoder_kl))
            # Termination policy: PPO on the Bernoulli stop decision of every
            # running tick, sharing the owning token's normalized advantage.
            # Per-tick states are rollout-detached, so gradients stay inside
            # the stop head; the shared backbone is steered by the code PPO.
            # train_stop_head=false freezes the SFT stop head (decision timing
            # stays expert-aligned while Plan A trains code + decoder).
            if train_stop_head and stop_count:
                stop_order = torch.randperm(stop_count, device=device)
                for start in range(0, stop_count, minibatch_size):
                    s_index = stop_order[start:start + minibatch_size]
                    stop_logits = actor.stop_head(
                        batch["stop_states"].index_select(0, s_index),
                    ).squeeze(-1)
                    triggered = batch["stop_triggered"].index_select(0, s_index)
                    new_logp = torch.where(
                        triggered,
                        nn.functional.logsigmoid(stop_logits),
                        nn.functional.logsigmoid(-stop_logits),
                    )
                    old_logp = batch["stop_old_logps"].index_select(0, s_index)
                    advantages = batch["stop_advantages"].index_select(0, s_index)
                    ratio = (new_logp - old_logp).exp()
                    surrogate = torch.minimum(
                        ratio * advantages,
                        ratio.clamp(1.0 - clip, 1.0 + clip) * advantages,
                    )
                    sigma = torch.sigmoid(stop_logits)
                    entropy = (
                        -sigma * torch.log(sigma.clamp_min(1e-8))
                        - (1.0 - sigma) * torch.log((1.0 - sigma).clamp_min(1e-8))
                    )
                    stop_loss = -surrogate.mean() - entropy_weight * entropy.mean()
                    actor_optimizer.zero_grad(set_to_none=True)
                    stop_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                    actor_optimizer.step()
                    with torch.no_grad():
                        stop_losses.append(float(stop_loss))

        # Low-level (tick-level) PPO: one transition per decoded atom, with
        # its own advantage A_t = r_t + γ V_L(s_{t+1}, z) − V_L(s_t, z) from
        # the low-level critic and its own ratio — never combined with the
        # option ratio (a joint ratio grows variance with token length and
        # mis-credits the segment-start return to every later action).
        if rl_stage in ("decoder_only", "joint_twolevel") and decode_count:
            values, tick_advantages = _tick_level_gae(
                batch, tokenizer, low_critic, gamma, gae_lambda,
            )
            code_embeddings = _decode_code_embeddings(batch, tokenizer)
            for _ in range(int(cfg.get("decoder_ppo_epochs", 4))):
                order = torch.randperm(decode_count, device=device)
                for start in range(0, decode_count, minibatch_size):
                    index = order[start:start + minibatch_size]
                    dec_parent = batch["actions"][batch["decode_tokens"][index]]
                    gc, cc = tokenizer.split_codes(dec_parent)
                    frame = batch["decode_frames"][index]
                    dec_logits = tokenizer.decode_step(
                        patch=frame[:, :patch_channels],
                        distance=frame[:, 2 * patch_channels:],
                        geometry=tokenizer.geometry_codebook(gc),
                        coordination=tokenizer.coordination_codebook(cc),
                        dynamic=frame[:, patch_channels:2 * patch_channels],
                        recurrent_context=batch["decode_states"][index],
                    )
                    dec_dist = torch.distributions.Categorical(logits=dec_logits)
                    dec_logp = dec_dist.log_prob(batch["decode_actions"][index])
                    ratio = (dec_logp - batch["decode_old_logps"][index]).exp()
                    tick_adv = tick_advantages[index]
                    surrogate = torch.minimum(
                        ratio * tick_adv,
                        ratio.clamp(1.0 - clip, 1.0 + clip) * tick_adv,
                    )
                    decoder_loss = -surrogate.mean()
                    if kl_decoder_weight > 0:
                        with torch.no_grad():
                            ref_gc, ref_cc = reference_tokenizer.split_codes(dec_parent)
                            ref_logits = reference_tokenizer.decode_step(
                                patch=frame[:, :patch_channels],
                                distance=frame[:, 2 * patch_channels:],
                                geometry=reference_tokenizer.geometry_codebook(ref_gc),
                                coordination=reference_tokenizer.coordination_codebook(ref_cc),
                                dynamic=frame[:, patch_channels:2 * patch_channels],
                                recurrent_context=batch["decode_states"][index],
                            )
                        decoder_kl = (
                            dec_dist.probs
                            * (dec_dist.logits.log_softmax(-1) - ref_logits.log_softmax(-1))
                        ).sum(-1).mean()
                        decoder_loss = decoder_loss + kl_decoder_weight * decoder_kl
                    decoder_optimizer.zero_grad(set_to_none=True)
                    decoder_loss.backward()
                    nn.utils.clip_grad_norm_(decoder_param_list, max_grad_norm)
                    decoder_optimizer.step()
                    with torch.no_grad():
                        decoder_samples += int(len(index))
                        tick_advs.append(float(tick_adv.mean()))
                        if kl_decoder_weight > 0:
                            decoder_kls.append(float(decoder_kl))
            # Low-level critic: regression on the tick-level returns
            # (this iteration's V_L values + GAE advantages).
            returns = values + tick_advantages
            for _ in range(int(cfg.get("low_critic_epochs", 4))):
                order = torch.randperm(decode_count, device=device)
                for start in range(0, decode_count, minibatch_size):
                    index = order[start:start + minibatch_size]
                    predicted = low_critic(
                        batch["decode_states"].index_select(0, index),
                        code_embeddings.index_select(0, index),
                    )
                    low_loss = nn.functional.smooth_l1_loss(
                        predicted, returns.index_select(0, index),
                    )
                    low_critic_optimizer.zero_grad(set_to_none=True)
                    low_loss.backward()
                    nn.utils.clip_grad_norm_(low_critic.parameters(), max_grad_norm)
                    low_critic_optimizer.step()
                    with torch.no_grad():
                        low_critic_losses.append(float(low_loss))
            # SFT replay: a small amount of the original expert supervision
            # (reconstruction/margin/cycle) keeps the code->behavior binding
            # alive while RL adapts the decoder to the online distribution.
            if recon_loader is not None:
                # The tokenizer is kept in eval mode for decoder_only; both
                # RNNs (shared GRUCell + action_encoder GRU) run under cuDNN,
                # whose backward requires training mode. Flip the whole model:
                # the encoder stays frozen by optimizer selection (gradients
                # flow, no update) — same contract as the excluded backbone.
                tokenizer.train()
                recon_output = _tokenizer_step(tokenizer, next(iter(recon_loader)), device)
                decoder_optimizer.zero_grad(set_to_none=True)
                (recon_weight * recon_output["loss"]).backward()
                nn.utils.clip_grad_norm_(decoder_param_list, max_grad_norm)
                decoder_optimizer.step()
                tokenizer.eval()
                with torch.no_grad():
                    recon_losses.append(float(recon_output["loss"]))

        rewards = [transition.reward for rollout in rollouts for transition in rollout.transitions]
        row = {
            "iteration": iteration,
            "samples": sample_count,
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "individual_reward_mean": float(np.mean(rewards)),
            "individual_reward_std": float(np.std(rewards)),
            "completion_per_tick": float(sum(x.completions for x in rollouts) / sum(x.ticks for x in rollouts)),
            "progress_per_tick": float(sum(x.progress for x in rollouts) / sum(x.ticks for x in rollouts)),
            "safety_intervention_per_tick": float(sum(x.safety_interventions for x in rollouts) / sum(x.ticks for x in rollouts)),
            "stall_per_tick": float(sum(x.stalls for x in rollouts) / sum(x.ticks for x in rollouts)),
            "mean_goal_age": float(sum(x.mean_goal_age for x in rollouts) / len(rollouts)),
            "mean_token_duration": float(batch["durations"].mean()),
            "stop_policy_loss": float(np.mean(stop_losses)) if stop_losses else 0.0,
            "stop_trigger_rate": (
                float(batch["stop_triggered"].float().mean()) if stop_count else 0.0
            ),
            "policy_kl": float(np.mean(policy_kls)) if policy_kls else 0.0,
            "decoder_kl": float(np.mean(decoder_kls)) if decoder_kls else 0.0,
            "decoder_samples": decoder_samples,
            "tick_adv_mean": float(np.mean(tick_advs)) if tick_advs else 0.0,
            "low_critic_loss": float(np.mean(low_critic_losses)) if low_critic_losses else 0.0,
            "recon_loss": float(np.mean(recon_losses)) if recon_losses else 0.0,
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
                seed=seed, stop_threshold=stop_threshold,
            )
            divergence_best = None
            if best_checkpoint.exists():
                best_reference = load_dynamic_policy(str(best_checkpoint), device)
                divergence_best = measure_policy_divergence(
                    actor, best_reference, roots, tokenizer, patch_radius, plan_interval,
                    stall_threshold, device,
                    horizon=int(cfg.get("val_divergence_horizon", 64)),
                    sample_size=int(cfg.get("val_divergence_roots", 4)),
                    seed=seed, stop_threshold=stop_threshold,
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
                    "tokenizer_state": tokenizer.state_dict() if decoder_optimizer is not None else None,
                    "tokenizer_config": asdict(tokenizer.config) if decoder_optimizer is not None else None,
                    "decoder_optimizer": (
                        decoder_optimizer.state_dict() if decoder_optimizer is not None else None
                    ),
                    "low_critic_state": low_critic.state_dict() if low_critic is not None else None,
                    "low_critic_optimizer": (
                        low_critic_optimizer.state_dict() if low_critic_optimizer is not None else None
                    ),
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
                "tokenizer_state": tokenizer.state_dict() if decoder_optimizer is not None else None,
                "tokenizer_config": asdict(tokenizer.config) if decoder_optimizer is not None else None,
                "decoder_optimizer": (
                    decoder_optimizer.state_dict() if decoder_optimizer is not None else None
                ),
                "low_critic_state": low_critic.state_dict() if low_critic is not None else None,
                "low_critic_optimizer": (
                    low_critic_optimizer.state_dict() if low_critic_optimizer is not None else None
                ),
                "metrics": metrics,
                "best": best_snapshot,
            }, training_checkpoint)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor.checkpoint(), checkpoint)
    torch.save(critic.checkpoint(), checkpoint.with_name("critic_event_ctde.pt"))
    if low_critic is not None:
        torch.save(low_critic.checkpoint(), checkpoint.with_name("low_critic_event_ctde.pt"))
    if best_snapshot is not None and best_checkpoint.exists():
        # Checkpoint selection: the canonical final files carry the
        # best-validation actor, not the last training iteration, so the
        # standard evaluate command measures the selected policy.
        shutil.copy2(best_checkpoint, checkpoint)
        shutil.copy2(best_critic_path, checkpoint.with_name("critic_event_ctde.pt"))
    val_path = run_dir / "models" / "policy_event_ctde_val.pt"
    val_path.unlink(missing_ok=True)
    final_iteration = int(metrics[-1]["iteration"]) if metrics else 0
    torch.save({
        "iteration": final_iteration,
        "actor_state": actor.state_dict(),
        "critic_state": critic.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
        "tokenizer_state": tokenizer.state_dict() if decoder_optimizer is not None else None,
        "decoder_optimizer": (
            decoder_optimizer.state_dict() if decoder_optimizer is not None else None
        ),
        "metrics": metrics,
        "best": best_snapshot,
    }, training_checkpoint)
    if decoder_optimizer is not None:
        # The RL-refined decoder is the tokenizer used online; persist it over
        # the SFT tokenizer (backed up) so the standard evaluate command
        # measures the joint policy, not a silent SFT mix.
        tokenizer_path = run_dir / "models" / "tokenizer_event.pt"
        sft_backup = run_dir / "models" / "tokenizer_event_sft.bak"
        if not sft_backup.exists():
            shutil.copy2(tokenizer_path, sft_backup)
        torch.save(tokenizer.checkpoint(), tokenizer_path)
        print(json.dumps({
            "tokenizer_persisted": str(tokenizer_path),
            "tokenizer_sft_backup": str(sft_backup),
        }), flush=True)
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
