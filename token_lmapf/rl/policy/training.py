from __future__ import annotations

import gc
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ...models.policy_models import (
    PolicyRLConfig,
    PolicyRLToken,
    load_policy_rl_checkpoint,
)
from .rollout import (
    BoundaryReason,
    CentralState,
    TokenTransition,
    _policy_rl_rollout_job,
    gaussian_log_prob,
)
from ..share.runtime import (
    _sample_distinct_scenario_jobs,
    preprocess_rollout_distance_fields,
)
from ..share.ppo import PPOTrainerBase
from ..share.rollout import RolloutRuntime



def joint_gaussian_kl(
    mean: torch.Tensor,
    std: torch.Tensor,
    reference_mean: torch.Tensor,
    reference_std: torch.Tensor,
) -> torch.Tensor:
    return (
        torch.log(reference_std / std)
        + (std.square() + (mean - reference_mean).square())
        / (2.0 * reference_std.square())
        - 0.5
    ).sum(-1)



def duration_limited_returns(
    transitions: list[TokenTransition],
    gamma: float,
    n_step_tokens: int,
    n_step_max_ticks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    returns: list[float] = []
    advantages: list[float] = []
    for start in range(len(transitions)):
        total = 0.0
        elapsed = 0
        included = 0
        terminal = False
        index = start
        while index < len(transitions):
            transition = transitions[index]
            total += (float(gamma) ** elapsed) * transition.token_reward
            elapsed += transition.duration
            included += 1
            terminal = transition.episode_terminal
            index += 1
            if terminal or included >= int(n_step_tokens) or elapsed >= int(n_step_max_ticks):
                break
        if not terminal:
            bootstrap = (
                transitions[index].old_value
                if index < len(transitions)
                else transitions[index - 1].next_value
            )
            total += (float(gamma) ** elapsed) * bootstrap
        returns.append(total)
        advantages.append(total - transitions[start].old_value)
    return torch.tensor(returns, dtype=torch.float32), torch.tensor(advantages, dtype=torch.float32)


def _save_policy_rl(model: PolicyRLToken, twin, path: Path) -> None:
    checkpoint = model.checkpoint()
    checkpoint["twin_state_dict"] = twin.state_dict()
    torch.save(checkpoint, path)



def _pad_central_states(states: list[CentralState]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_agents = max(int(state.hidden.shape[0]) for state in states)
    hidden_dim = int(states[0].hidden.shape[-1])
    latent_dim = int(states[0].active_latents.shape[-1])
    tuple_dim = hidden_dim + latent_dim + 8
    tuples = torch.zeros(len(states), max_agents, tuple_dim)
    mask = torch.zeros(len(states), max_agents, dtype=torch.bool)
    for row, state in enumerate(states):
        count = int(state.hidden.shape[0])
        focal_flag = torch.zeros(count)
        focal_flag[state.focal_index] = 1.0
        relative_position = (
            state.normalized_position
            - state.normalized_position[state.focal_index]
        )
        tuples[row, :count] = torch.cat((
            state.hidden,
            state.active_latents,
            state.normalized_age[:, None],
            relative_position,
            state.relative_goal,
            torch.stack((state.active, state.interrupted, focal_flag), -1),
        ), -1)
        mask[row, :count] = True
    remaining = torch.tensor([state.remaining_time for state in states])
    return tuples, mask, remaining


class PolicyRLPPOTrainer(PPOTrainerBase):
    def __init__(
        self,
        model: PolicyRLToken,
        reference: PolicyRLToken,
        config: dict,
        device: torch.device,
    ):
        self.model = model
        self.reference = reference.eval()
        self.config = config
        self.device = device
        self.beta = float(config["reference_kl_initial_beta"])
        self.actor_parameters = [
            *model.policy_planner.parameters(), *model.latent_head.parameters(),
        ]
        self.std_parameters = list(model.latent_std_head.parameters())
        self.critic_parameters = [
            *model.policy_critic_tuple.parameters(), *model.policy_value_head.parameters(),
        ]
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in [
            *self.actor_parameters, *self.std_parameters, *self.critic_parameters,
        ]:
            parameter.requires_grad_(True)
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.AdamW(
            self.actor_parameters, lr=float(config["actor_learning_rate"]),
        )
        self.std_optimizer = torch.optim.AdamW(
            self.std_parameters, lr=float(config["std_learning_rate"]),
        )
        self.critic_optimizer = torch.optim.AdamW(
            self.critic_parameters, lr=float(config["critic_learning_rate"]),
        )

    def update(self, transitions: list[TokenTransition], seed: int) -> dict[str, float]:
        returns = torch.tensor([transition.return_target for transition in transitions])
        raw_advantages = torch.tensor([
            transition.advantage for transition in transitions
        ])
        advantages = self.normalize_advantages(raw_advantages)
        old_log_prob = torch.tensor([transition.old_log_prob for transition in transitions])
        central_states = [transition.central_state for transition in transitions]
        sample_count = len(transitions)
        minibatch = int(self.config.get("ppo_minibatch_size", sample_count))
        generator = torch.Generator().manual_seed(int(seed))
        totals = {
            "actor_loss": 0.0, "critic_loss": 0.0, "joint_kl": 0.0,
            "approx_kl": 0.0, "clip_fraction": 0.0, "std_anchor": 0.0,
            "updates": 0.0,
            "advantage_variance": float(raw_advantages.var(unbiased=False)),
        }
        self.model.eval()
        for indices in self.minibatches(
            sample_count, minibatch, int(self.config["ppo_epochs"]),
            generator, torch.device("cpu"),
        ):
            state_indices = indices.tolist()
            local_h = torch.stack([
                transitions[index].local_hidden for index in state_indices
            ]).to(self.device)
            local_spatial = torch.stack([
                transitions[index].local_spatial for index in state_indices
            ]).to(self.device)
            sampled_mb = torch.stack([
                transitions[index].sampled_latent for index in state_indices
            ]).to(self.device)
            old_log_prob_mb = old_log_prob.index_select(0, indices).to(self.device)
            advantages_mb = advantages.index_select(0, indices).to(self.device)
            mean, std = self.model.issue_latent_stats(local_h, local_spatial)
            with torch.no_grad():
                reference_mean, reference_std = self.reference.issue_latent_stats(
                    local_h, local_spatial,
                )
            new_log_prob = gaussian_log_prob(
                sampled_mb, mean, std,
            )
            actor_loss, approx_kl, clip_fraction = self.clipped_policy_loss(
                new_log_prob, old_log_prob_mb, advantages_mb,
                float(self.config["ppo_clip_ratio"]),
            )
            joint_kl = joint_gaussian_kl(
                mean, std, reference_mean, reference_std,
            ).mean()
            initial_std = float(self.model.policy_rl_config.latent_std_init)
            std_anchor = (torch.log(std) - math.log(initial_std)).square().mean()
            actor_objective = (
                actor_loss + self.beta * joint_kl
                + float(self.config["std_anchor_weight"]) * std_anchor
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.std_optimizer.zero_grad(set_to_none=True)
            actor_objective.backward()
            torch.nn.utils.clip_grad_norm_(
                [*self.actor_parameters, *self.std_parameters],
                float(self.config["max_grad_norm"]),
            )
            self.actor_optimizer.step()
            self.std_optimizer.step()

            central_tuples, central_mask, remaining = _pad_central_states([
                central_states[index] for index in state_indices
            ])
            central_tuples = central_tuples.to(self.device)
            central_mask = central_mask.to(self.device)
            remaining = remaining.to(self.device)
            returns_mb = returns.index_select(0, indices).to(self.device)
            values = self.model.policy_value(
                local_h.detach(), central_tuples, central_mask, remaining,
            )
            critic_loss = F.huber_loss(values, returns_mb)
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.critic_parameters, float(self.config["max_grad_norm"]),
            )
            self.critic_optimizer.step()
            totals["actor_loss"] += float(actor_loss.detach())
            totals["critic_loss"] += float(critic_loss.detach())
            totals["joint_kl"] += float(joint_kl.detach())
            totals["approx_kl"] += float(approx_kl.detach())
            totals["clip_fraction"] += float(clip_fraction.detach())
            totals["std_anchor"] += float(std_anchor.detach())
            totals["updates"] += 1.0
        updates = totals["updates"]
        for key in totals:
            if key not in {"updates", "advantage_variance"}:
                totals[key] /= updates
        prediction_chunks = []
        std_chunks = []
        reference_kl_sum = 0.0
        reference_kl_count = 0
        with torch.no_grad():
            for start in range(0, sample_count, minibatch):
                stop = min(start + minibatch, sample_count)
                diagnostic_transitions = transitions[start:stop]
                local_h = torch.stack([
                    transition.local_hidden for transition in diagnostic_transitions
                ]).to(self.device)
                local_spatial = torch.stack([
                    transition.local_spatial for transition in diagnostic_transitions
                ]).to(self.device)
                central_tuples, central_mask, remaining = _pad_central_states(
                    central_states[start:stop]
                )
                predicted = self.model.policy_value(
                    local_h, central_tuples.to(self.device),
                    central_mask.to(self.device), remaining.to(self.device),
                )
                current_mean, std_values = self.model.issue_latent_stats(
                    local_h, local_spatial,
                )
                reference_mean, reference_std = self.reference.issue_latent_stats(
                    local_h, local_spatial,
                )
                reference_kl = joint_gaussian_kl(
                    current_mean, std_values, reference_mean, reference_std,
                )
                reference_kl_sum += float(reference_kl.sum())
                reference_kl_count += int(reference_kl.numel())
                prediction_chunks.append(predicted.cpu())
                std_chunks.append(std_values.cpu().reshape(-1))
        predicted = torch.cat(prediction_chunks)
        all_std = torch.cat(std_chunks)
        variance = returns.var(unbiased=False)
        totals["critic_explained_variance"] = float(
            1.0 - (returns - predicted).var(unbiased=False) / variance
        ) if float(variance) > 0.0 else 0.0
        cfg = self.model.policy_rl_config
        span = cfg.latent_std_max - cfg.latent_std_min
        totals["std_mean"] = float(all_std.mean())
        totals["std_p95"] = float(torch.quantile(all_std, 0.95))
        totals["std_min_saturation"] = float(
            (all_std <= cfg.latent_std_min + 0.01 * span).float().mean()
        )
        totals["std_max_saturation"] = float(
            (all_std >= cfg.latent_std_max - 0.01 * span).float().mean()
        )
        totals["joint_kl"] = reference_kl_sum / max(reference_kl_count, 1)
        target = float(self.config["reference_joint_kl_target"])
        if totals["joint_kl"] > 1.5 * target:
            self.beta *= 2.0
        elif totals["joint_kl"] < (2.0 / 3.0) * target:
            self.beta *= 0.5
        totals["kl_beta"] = self.beta
        return totals


def _attach_returns(
    rollout_results: list[dict], cfg: dict,
) -> list[TokenTransition]:
    flat: list[TokenTransition] = []
    gamma = float(cfg["gamma"])
    for result in rollout_results:
        by_agent: dict[int, list[TokenTransition]] = {}
        for transition in result["transitions"]:
            by_agent.setdefault(transition.agent_id, []).append(transition)
        for sequence in by_agent.values():
            sequence.sort(key=lambda transition: transition.start_tick)
            returns, advantages = duration_limited_returns(
                sequence, gamma, int(cfg["n_step_tokens"]), int(cfg["n_step_max_ticks"]),
            )
            for transition, value, advantage in zip(sequence, returns, advantages):
                transition.return_target = float(value)
                transition.advantage = float(advantage)
                flat.append(transition)
    return flat


def _summarize_policy_rollouts(rollouts: list[dict]) -> dict:
    boundary_counts = {reason.value: 0 for reason in BoundaryReason}
    for result in rollouts:
        for reason, count in result["boundary_counts"].items():
            boundary_counts[reason] += count
    return {
        "mean_token_duration": float(np.mean([
            result["mean_duration"] for result in rollouts
        ])),
        "train_individual_discounted_return": float(np.mean([
            result["discounted_completion_return"] for result in rollouts
        ])),
        "train_team_throughput": float(np.mean([
            result["throughput"] for result in rollouts
        ])),
        "sampled_mean_action_change": float(np.mean([
            result["sampled_mean_action_change"] for result in rollouts
        ])),
        "boundary_counts": boundary_counts,
    }


def train_policy_rl(
    config: dict,
    run_dir: Path,
    source_path: Path,
    output_path: Path,
    device: torch.device,
    seed: int,
    pool: ProcessPoolExecutor | None = None,
) -> tuple[Path, dict]:
    policy_cfg = config["policy_rl"]
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    std_config = PolicyRLConfig(
        latent_std_min=float(policy_cfg["latent_std_min"]),
        latent_std_init=float(policy_cfg["latent_std_init"]),
        latent_std_max=float(policy_cfg["latent_std_max"]),
        token_cap=int(policy_cfg["token_cap"]),
    )
    from ...pogema.evaluation import _native_jobs

    agent_counts = policy_cfg["rollout_agent_counts"]
    jobs_per_iteration = int(policy_cfg["rollout_jobs_per_iteration"])
    candidates = list(_native_jobs(
        config, start_offset=0,
        count=int(policy_cfg.get("scenario_pool", config["data"]["train_episodes"])),
        agent_counts=agent_counts,
    ))
    validation_count = int(policy_cfg["validation_jobs"])
    validation_candidates = list(_native_jobs(
        config, tail=int(policy_cfg.get(
            "validation_scenario_pool", config["data"]["val_episodes"],
        )), agent_counts=agent_counts,
    ))
    validation_jobs = _sample_distinct_scenario_jobs(
        validation_candidates, validation_count, seed + 90_000_000,
    )
    distance_cache = preprocess_rollout_distance_fields(
        [*candidates, *validation_jobs], run_dir / "cache" / "distance_fields",
        int(config["data"].get("patch_radius", 5)),
    )
    rollout_device = str(policy_cfg.get("rollout_device", "cpu"))
    history = []
    best_score = -math.inf
    stale = 0
    with RolloutRuntime(
        config, policy_cfg, _policy_rl_rollout_job,
        max(jobs_per_iteration, validation_count),
        pool=pool, temp_prefix="token_lmapf_policy_rl_",
    ) as rollout:
        latest_path = rollout.path("latest.pt")
        best_path = rollout.path("best.pt")
        model, twin = load_policy_rl_checkpoint(str(source_path), device)
        reference, _ = load_policy_rl_checkpoint(
            str(source_path), device, load_twin=False,
        )
        assert twin is not None
        if model.policy_rl_config != std_config:
            raise ValueError(
                "policy_rl configuration differs from the source checkpoint; "
                "train-policy and policy-rl must use one PolicyRLToken contract"
            )
        trainer = PolicyRLPPOTrainer(model, reference, policy_cfg, device)
        _save_policy_rl(model, twin, latest_path)
        _save_policy_rl(model, twin, best_path)
        snapshot = rollout.path("rollout.pt")
        for iteration in range(1, int(policy_cfg["iterations"]) + 1):
            iteration_seed = seed + iteration * 100_000
            jobs = _sample_distinct_scenario_jobs(
                candidates, jobs_per_iteration, iteration_seed,
            )
            _save_policy_rl(model, twin, snapshot)
            rollouts = rollout.collect(
                snapshot, jobs, iteration_seed, rollout_device, distance_cache,
                f"policy RL {iteration}", flatten_results=True,
                deterministic=False, metrics_only=False,
            )
            transitions = _attach_returns(rollouts, policy_cfg)
            update = trainer.update(transitions, iteration_seed + 17)
            transition_count = len(transitions)
            train_metrics = _summarize_policy_rollouts(rollouts)
            del transitions, rollouts
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _save_policy_rl(model, twin, latest_path)
            validation = rollout.collect(
                latest_path, validation_jobs, seed + 90_000_000,
                rollout_device, distance_cache,
                f"policy validation {iteration}", flatten_results=True,
                deterministic=True, metrics_only=True,
            )
            validation_score = float(np.mean([
                result["discounted_completion_return"] for result in validation
            ]))
            del validation
            row = {
                "iteration": iteration,
                "transitions": transition_count,
                "validation_individual_discounted_return": validation_score,
                **train_metrics,
                **update,
            }
            history.append(row)
            print(json.dumps({"stage": "policy_rl", **row}))
            if validation_score > best_score + float(policy_cfg["min_delta"]):
                best_score = validation_score
                stale = 0
                _save_policy_rl(model, twin, best_path)
            else:
                stale += 1
            if stale >= int(policy_cfg["patience"]):
                break
        model, twin = load_policy_rl_checkpoint(str(best_path), device)
        _save_policy_rl(model, twin, output_path)
    result = {
        "history": history,
        "best_validation_individual_discounted_return": best_score,
        "completed_iterations": len(history),
    }
    (metrics_dir / "policy_rl.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path, result
