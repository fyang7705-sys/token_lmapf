"""Online-dual decoder RL in the real environment."""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from ...models.policy_models import (
    load_policy_rl_checkpoint,
)
from .rollout import _decoder_rl_rollout_job
from ..share.ppo import PPOTrainerBase
from ..share.rollout import RolloutRuntime
from ..share.runtime import (
    _sample_distinct_scenario_jobs,
    preprocess_rollout_distance_fields,
)
from ...training.runtime import seed_everything

# Decoder RL trains only the low-level execution branch and its critic.
LOW_LEVEL = (
    "decoder_backbone.", "gru_l.", "latent_decoder.",
)


def _decoder_checkpoint_path(models_dir: Path, method: str) -> Path:
    """Checkpoint namespace for decoder RL."""
    return models_dir / f"online_dual_decoder_rl_{method}.pt"


def _save_system(system, twin, path: Path) -> None:
    """Persist the system checkpoint plus the frozen twin's weights.

    The unified checkpoint always embeds the frozen tokenizer twin.
    """
    ckpt = system.checkpoint()
    ckpt["twin_state_dict"] = twin.state_dict()
    torch.save(ckpt, path)


def _decoder_rl_parameter_groups(
    system: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Freeze the high-level policy and expose decoder actor/critic parameters."""
    actor: list[torch.nn.Parameter] = []
    critic: list[torch.nn.Parameter] = []
    for name, parameter in system.named_parameters():
        is_actor = name.startswith(LOW_LEVEL)
        is_critic = name.startswith("centralized_value_head.")
        parameter.requires_grad_(is_actor or is_critic)
        if is_critic:
            critic.append(parameter)
        elif is_actor:
            actor.append(parameter)
    return actor, critic


def _ppo_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    old_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return PPOTrainerBase.tick_gae(rewards, dones, old_values, gamma, gae_lambda)


def _ppo_clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return PPOTrainerBase.clipped_policy_loss(
        new_log_probs, old_log_probs, advantages, clip_ratio,
    )


def _empty_decoder_metrics() -> dict[str, float]:
    return {
        "loss": 0.0, "reward": 0.0,
        "progress": 0.0, "latent_sample_std": 0.0,
        "invalid": 0.0, "blocked": 0.0, "goals": 0.0,
        "steps": 0.0, "segments": 0,
        "tick_consistency_mse_sum": 0.0,
        "segment_consistency_mse_sum": 0.0,
        "tick_consistency_reward": 0.0,
        "segment_consistency_reward": 0.0,
        "approx_kl": 0.0, "clip_fraction": 0.0, "ppo_updates": 0,
        "actor_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
        "policy_tokens": 0, "policy_duration_sum": 0.0,
        "policy_duration_count": 0,
    }


def _prepare_decoder_ppo_batch(
    results: list[dict], gamma: float, gae_lambda: float, device: torch.device,
) -> tuple[dict[str, torch.Tensor] | None, dict[str, float]]:
    """Compute GAE, aggregate rollout metrics, and move one PPO batch to the learner."""
    totals = _empty_decoder_metrics()
    nonempty = [result for result in results if int(result["steps"]) > 0]
    for result in nonempty:
        advantages, returns = _ppo_gae(
            result["rewards"].float(), result["dones"].bool(),
            result["old_values"].float(), gamma, gae_lambda,
        )
        result["advantages"] = advantages
        result["returns"] = returns
        for key in (
            "reward", "progress", "latent_sample_std",
            "invalid", "blocked", "goals", "steps", "segments",
            "tick_consistency_mse_sum", "segment_consistency_mse_sum",
            "tick_consistency_reward", "segment_consistency_reward",
            "policy_tokens", "policy_duration_sum",
            "policy_duration_count",
        ):
            totals[key] += result[key]
    if not nonempty:
        return None, totals

    batch = {
        "frames": torch.cat([
            result["frames"].reshape(-1, *result["frames"].shape[2:])
            for result in nonempty
        ]),
        "latents": torch.cat([
            result["latents"].reshape(-1, result["latents"].shape[-1])
            for result in nonempty
        ]),
        "actions": torch.cat([
            result["actions"].reshape(-1) for result in nonempty
        ]),
        "old_log_probs": torch.cat([
            result["old_log_probs"].reshape(-1) for result in nonempty
        ]),
        "low_inputs": torch.cat([
            result["low_inputs"].reshape(-1, result["low_inputs"].shape[-1])
            for result in nonempty
        ]),
        "centralized_contexts": torch.cat([
            result["centralized_contexts"].reshape(
                -1, result["centralized_contexts"].shape[-1],
            )
            for result in nonempty
        ]),
        "advantages": PPOTrainerBase.normalize_advantages(torch.cat([
            result["advantages"].reshape(-1) for result in nonempty
        ])),
        "returns": torch.cat([
            result["returns"].reshape(-1) for result in nonempty
        ]),
    }
    return {
        name: tensor.to(
            device=device,
            dtype=torch.float32 if name in {
                "frames", "latents", "low_inputs", "centralized_contexts",
            } else None,
            non_blocking=True,
        )
        for name, tensor in batch.items()
    }, totals


def _update_decoder_ppo(
    system,
    batch: dict[str, torch.Tensor] | None,
    actor_parameters: list[torch.nn.Parameter],
    critic_parameters: list[torch.nn.Parameter],
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    decoder_cfg: dict,
    seed: int,
) -> dict[str, float]:
    """Run PPO minibatches for the decoder actor and centralized critic."""
    metrics = {
        "loss": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0,
        "ppo_updates": 0, "actor_loss": 0.0, "value_loss": 0.0,
        "entropy": 0.0,
    }
    if batch is None:
        return metrics

    sample_count = int(batch["actions"].numel())
    ppo_epochs = int(decoder_cfg["ppo_epochs"])
    minibatch_size = int(decoder_cfg["ppo_minibatch_size"])
    clip_ratio = float(decoder_cfg["ppo_clip_ratio"])
    entropy_weight = float(decoder_cfg.get("entropy_weight", 0.0))
    value_weight = float(decoder_cfg["value_weight"])
    actor_grad_norm = float(decoder_cfg["actor_max_grad_norm"])
    critic_grad_norm = float(decoder_cfg["critic_max_grad_norm"])
    generator = torch.Generator(device=batch["actions"].device).manual_seed(seed)

    for _ in range(ppo_epochs):
        permutation = torch.randperm(
            sample_count, generator=generator, device=batch["actions"].device,
        )
        for lo in range(0, sample_count, minibatch_size):
            indices = permutation[lo : lo + minibatch_size]
            frames = batch["frames"].index_select(0, indices)
            latents = batch["latents"].index_select(0, indices)
            low_inputs = batch["low_inputs"].index_select(0, indices)
            decoder_spatial = system.decoder_backbone(frames)
            low_state = system.gru_l(
                decoder_spatial.mean(dim=(2, 3)), low_inputs.detach(),
            )
            distribution = torch.distributions.Categorical(logits=system.decode(
                decoder_spatial, latents, low_state,
            ))
            new_log_probs = distribution.log_prob(
                batch["actions"].index_select(0, indices),
            )
            actor_loss, approx_kl, clip_fraction = _ppo_clipped_policy_loss(
                new_log_probs,
                batch["old_log_probs"].index_select(0, indices),
                batch["advantages"].index_select(0, indices),
                clip_ratio,
            )
            entropy = distribution.entropy().mean()
            actor_objective = actor_loss - entropy_weight * entropy

            values = system.centralized_decoder_value(
                latents.detach(), low_state.detach(),
                batch["centralized_contexts"].index_select(0, indices).detach(),
            )
            value_loss = torch.nn.functional.mse_loss(
                values, batch["returns"].index_select(0, indices),
            )
            critic_objective = value_weight * value_loss

            actor_optimizer.zero_grad(set_to_none=True)
            actor_objective.backward()
            torch.nn.utils.clip_grad_norm_(actor_parameters, actor_grad_norm)
            actor_optimizer.step()
            critic_optimizer.zero_grad(set_to_none=True)
            critic_objective.backward()
            torch.nn.utils.clip_grad_norm_(critic_parameters, critic_grad_norm)
            critic_optimizer.step()

            metrics["loss"] += float(actor_objective.detach() + critic_objective.detach())
            metrics["approx_kl"] += float(approx_kl.detach())
            metrics["clip_fraction"] += float(clip_fraction.detach())
            metrics["actor_loss"] += float(actor_loss.detach())
            metrics["value_loss"] += float(value_loss.detach())
            metrics["entropy"] += float(entropy.detach())
            metrics["ppo_updates"] += 1

    updates = max(int(metrics["ppo_updates"]), 1)
    for key in (
        "loss", "approx_kl", "clip_fraction", "actor_loss", "value_loss", "entropy",
    ):
        metrics[key] /= updates
    return metrics


def _environment_decoder_rl_update(
    system,
    twin,
    cfg: dict,
    device: torch.device,
    seed_offset: int,
    distance_cache_root: Path,
    pool: ProcessPoolExecutor | None = None,
) -> dict[str, float]:
    decoder_cfg = cfg.get("decoder_rl", {}) or {}
    actor_parameters, critic_parameters = _decoder_rl_parameter_groups(system)

    from ...pogema.evaluation import _native_jobs

    rollout_workers = int(decoder_cfg.get("rollout_workers", 4))
    jobs_per_epoch = int(decoder_cfg.get("rollout_jobs_per_epoch", rollout_workers))
    agent_counts = decoder_cfg.get("rollout_agent_counts")
    train_scenarios = int(decoder_cfg.get(
        "scenario_pool", cfg["data"].get("train_episodes", jobs_per_epoch),
    ))
    candidate_jobs = list(_native_jobs(
        cfg, start_offset=0, count=train_scenarios, agent_counts=agent_counts,
    ))
    if not candidate_jobs:
        raise ValueError("decoder RL has no training scenarios")

    actor_learning_rate = float(decoder_cfg.get("learning_rate", 1e-5))
    critic_learning_rate = float(decoder_cfg.get(
        "critic_learning_rate", actor_learning_rate,
    ))
    actor_optimizer = torch.optim.AdamW(actor_parameters, lr=actor_learning_rate)
    critic_optimizer = torch.optim.AdamW(critic_parameters, lr=critic_learning_rate)
    max_epochs = int(decoder_cfg.get("max_epochs", decoder_cfg.get("epochs", 8)))
    min_epochs = int(decoder_cfg.get("min_epochs", 1))
    patience = int(decoder_cfg.get("patience", 2))
    min_delta = float(decoder_cfg.get("min_delta", 1e-4))
    gamma = float(decoder_cfg.get("gamma", 0.97))
    gae_lambda = float(decoder_cfg.get("gae_lambda", 0.95))
    rollout_device = str(decoder_cfg.get("rollout_device", "cpu"))
    validation_jobs_count = int(decoder_cfg.get(
        "validation_jobs", min(jobs_per_epoch, 8),
    ))
    validation_scenarios = int(decoder_cfg.get(
        "validation_scenario_pool", cfg["data"].get("val_episodes", validation_jobs_count),
    ))
    validation_agent_counts = decoder_cfg.get("validation_agent_counts", agent_counts)
    validation_seed = int(seed_offset) + 80_000_000
    validation_candidate_jobs = list(_native_jobs(
        cfg,
        tail=validation_scenarios,
        agent_counts=validation_agent_counts,
    ))
    if not validation_candidate_jobs:
        raise ValueError(
            "decoder_rl fixed validation has no scenarios; check "
            "validation_start_offset / validation_scenario_pool against the "
            "scenario pool"
        )
    validation_jobs_fixed = _sample_distinct_scenario_jobs(
        validation_candidate_jobs,
        validation_jobs_count,
        validation_seed,
    )
    distance_cache = preprocess_rollout_distance_fields(
        [*candidate_jobs, *validation_jobs_fixed],
        distance_cache_root, int(cfg["data"].get("patch_radius", 5)),
    )
    best_reward, stale = -math.inf, 0
    best_trainable_state = None
    best_metrics = None
    last = _empty_decoder_metrics()
    with RolloutRuntime(
        cfg, decoder_cfg, _decoder_rl_rollout_job,
        max(jobs_per_epoch, validation_jobs_count),
        pool=pool, temp_prefix="token_lmapf_decoder_rl_",
    ) as rollout:
        twin.to(device).eval()
        for parameter in twin.parameters():
            parameter.requires_grad_(False)
        snapshot_path = rollout.path("sampling.pt")
        for epoch in range(1, max_epochs + 1):
            epoch_seed = int(seed_offset) + epoch * 100_000
            jobs = _sample_distinct_scenario_jobs(candidate_jobs, jobs_per_epoch, epoch_seed)
            system.to(device).eval()
            _save_system(system, twin, snapshot_path)
            results = rollout.collect(
                snapshot_path, jobs, epoch_seed, rollout_device, distance_cache,
                f"decoder env rl {epoch}",
                show_progress=bool(decoder_cfg.get("progress", True)),
            )

            system.eval()
            batch, totals = _prepare_decoder_ppo_batch(
                results, gamma, gae_lambda, device,
            )
            totals.update(_update_decoder_ppo(
                system, batch,
                actor_parameters, critic_parameters,
                actor_optimizer, critic_optimizer,
                decoder_cfg, epoch_seed + 17,
            ))
            last = totals
            segment_denominator = max(totals["segments"], 1)
            reward_monitor = totals["reward"] / max(totals["steps"], 1)
            # Fixed validation rollout: evaluate the post-update system on
            # the same held-out jobs every epoch. Only this reward selects
            # the best checkpoint and drives early stopping.
            validation_snapshot_path = rollout.path("validation.pt")
            _save_system(system, twin, validation_snapshot_path)
            validation_results = rollout.collect(
                validation_snapshot_path, validation_jobs_fixed,
                validation_seed, rollout_device, distance_cache,
                f"decoder val {epoch}",
                show_progress=bool(decoder_cfg.get("progress", True)),
            )
            validation_segments = max(
                sum(int(result["segments"]) for result in validation_results), 1,
            )
            validation_steps = max(
                sum(int(result["steps"]) for result in validation_results), 1,
            )
            validation_reward_monitor = (
                sum(float(result["reward"]) for result in validation_results)
                / validation_steps
            )
            validation_tick_consistency_mse = (
                sum(float(result["tick_consistency_mse_sum"])
                    for result in validation_results)
                / validation_steps
            )
            validation_segment_consistency_mse = (
                sum(float(result["segment_consistency_mse_sum"])
                    for result in validation_results)
                / validation_segments
            )
            validation_metrics = {
                "validation_reward_score": validation_reward_monitor,
                "validation_tick_consistency_mse": validation_tick_consistency_mse,
                "validation_segment_consistency_mse": validation_segment_consistency_mse,
                "validation_goal_completion": (
                    sum(float(result["goals"]) for result in validation_results)
                    / validation_segments
                ),
                "validation_dynamic_blocked": (
                    sum(float(result["blocked"]) for result in validation_results)
                    / validation_segments
                ),
                "validation_invalid_static": (
                    sum(float(result["invalid"]) for result in validation_results)
                    / validation_segments
                ),
                "validation_segments": int(sum(
                    int(result["segments"]) for result in validation_results
                )),
            }
            print(json.dumps({
                "stage": "decoder_rl", "epoch": epoch,
                "loss": totals["loss"],
                "ppo_approx_kl": totals["approx_kl"],
                "ppo_clip_fraction": totals["clip_fraction"],
                "ppo_updates": totals["ppo_updates"],
                "mappo_actor_loss": totals["actor_loss"],
                "mappo_central_value_loss": totals["value_loss"],
                "mappo_entropy": totals["entropy"],
                "reward_score": reward_monitor,
                "validation_reward_score": validation_reward_monitor,
                "validation_tick_consistency_mse": validation_tick_consistency_mse,
                "validation_segment_consistency_mse": validation_segment_consistency_mse,
                "tick_consistency_mse": (
                    totals["tick_consistency_mse_sum"] / max(totals["steps"], 1)
                ),
                "segment_consistency_mse": (
                    totals["segment_consistency_mse_sum"] / segment_denominator
                ),
                "tick_consistency_reward": (
                    totals["tick_consistency_reward"] / max(totals["steps"], 1)
                ),
                "segment_consistency_reward": (
                    totals["segment_consistency_reward"] / max(totals["steps"], 1)
                ),
                "latent_sample_std": totals["latent_sample_std"] / max(totals["policy_tokens"], 1),
                "goal_completion": totals["goals"] / segment_denominator,
                "progress": totals["progress"] / segment_denominator,
                "invalid_static": totals["invalid"] / segment_denominator,
                "dynamic_blocked": totals["blocked"] / segment_denominator,
                "agent_ticks": totals["steps"],
                "segments": totals["segments"],
                "policy_tokens": totals["policy_tokens"],
            }))
            if validation_reward_monitor > best_reward + min_delta:
                best_reward, stale = validation_reward_monitor, 0
                # Save the post-update state (not the pre-rollout snapshot).
                best_trainable_state = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in system.named_parameters()
                    if parameter.requires_grad
                }
                best_metrics = dict(totals)
                best_metrics.update(validation_metrics)
            else:
                stale += 1
            if epoch >= min_epochs and patience > 0 and stale >= patience:
                break
    if best_trainable_state is not None:
        with torch.no_grad():
            for name, parameter in system.named_parameters():
                if name in best_trainable_state:
                    parameter.copy_(best_trainable_state[name].to(parameter.device))
        last = best_metrics
    result = {
        "decoder_loss": last["loss"],
        "decoder_reward_score": last["reward"] / max(last["steps"], 1),
        "decoder_goal_completion_rate": last["goals"] / max(last["segments"], 1),
        "decoder_progress": last["progress"] / max(last["segments"], 1),
        "decoder_latent_sample_std": last["latent_sample_std"] / max(last["policy_tokens"], 1),
        "decoder_invalid_static_rate": last["invalid"] / max(last["segments"], 1),
        "decoder_dynamic_block_rate": last["blocked"] / max(last["segments"], 1),
        "decoder_tick_consistency_mse": (
            last["tick_consistency_mse_sum"] / max(last["steps"], 1)
        ),
        "decoder_segment_consistency_mse": (
            last["segment_consistency_mse_sum"] / max(last["segments"], 1)
        ),
        "decoder_tick_consistency_reward": (
            last["tick_consistency_reward"] / max(last["steps"], 1)
        ),
        "decoder_segment_consistency_reward": (
            last["segment_consistency_reward"] / max(last["steps"], 1)
        ),
        "decoder_segments": int(last["segments"]),
        "decoder_epochs": float(epoch),
        "decoder_ppo_approx_kl": last["approx_kl"],
        "decoder_ppo_clip_fraction": last["clip_fraction"],
        "decoder_ppo_updates": int(last["ppo_updates"]),
        "decoder_mappo_actor_loss": last["actor_loss"],
        "decoder_mappo_central_value_loss": last["value_loss"],
        "decoder_mappo_entropy": last["entropy"],
        "policy_tokens": int(last["policy_tokens"]),
        "policy_mean_duration": (
            last["policy_duration_sum"] / max(last["policy_duration_count"], 1)
        ),
        "decoder_validation_reward_score": last.get(
            "validation_reward_score", best_reward,
        ),
        "decoder_validation_tick_consistency_mse": last.get(
            "validation_tick_consistency_mse", 0.0,
        ),
        "decoder_validation_segment_consistency_mse": last.get(
            "validation_segment_consistency_mse", 0.0,
        ),
        "decoder_validation_goal_completion": last.get(
            "validation_goal_completion", 0.0,
        ),
        "decoder_validation_dynamic_blocked": last.get(
            "validation_dynamic_blocked", 0.0,
        ),
        "decoder_validation_invalid_static": last.get(
            "validation_invalid_static", 0.0,
        ),
        "decoder_validation_segments": int(last.get("validation_segments", 0)),
    }
    return result


def run_decoder_rl_stage(
    source_path: Path, output_path: Path, run_dir: Path,
    cfg: dict, device: torch.device, seed: int,
    pool: ProcessPoolExecutor | None = None,
) -> tuple[Path, dict]:
    """Run only the real-environment decoder actor-critic stage."""
    seed_everything(seed + 5)

    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    system, twin = load_policy_rl_checkpoint(str(source_path), "cpu")
    assert twin is not None
    metrics = _environment_decoder_rl_update(
        system, twin, cfg, device, seed, run_dir / "cache" / "distance_fields",
        pool=pool,
    )
    system.to(device).eval()
    _save_system(system, twin, output_path)
    result = {
        "architecture": "deterministic_spatial_online_dual",
        **metrics,
    }
    (metrics_dir / "decoder_rl.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path, result
