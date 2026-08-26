from __future__ import annotations

import torch


class PPOTrainerBase:
    """Shared fixed-batch PPO mechanics for tick and asynchronous-token RL."""

    @staticmethod
    def normalize_advantages(advantages: torch.Tensor) -> torch.Tensor:
        if advantages.numel() < 2:
            return advantages
        return (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-6
        )

    @staticmethod
    def clipped_policy_loss(
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        clip_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_ratio = (new_log_probs - old_log_probs).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        clipped = ratio.clamp(1.0 - float(clip_ratio), 1.0 + float(clip_ratio))
        loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_fraction = ((ratio - 1.0).abs() > float(clip_ratio)).float().mean()
        return loss, approx_kl, clip_fraction

    @staticmethod
    def tick_gae(
        rewards: torch.Tensor,
        dones: torch.Tensor,
        old_values: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        next_value = torch.zeros_like(old_values[-1])
        advantage = torch.zeros_like(next_value)
        advantages = []
        returns = []
        for tick in reversed(range(rewards.shape[0])):
            not_done = (~dones[tick]).float()
            delta = rewards[tick] + float(gamma) * next_value * not_done - old_values[tick]
            advantage = delta + float(gamma) * float(gae_lambda) * not_done * advantage
            advantages.append(advantage)
            returns.append(advantage + old_values[tick])
            next_value = old_values[tick]
        return torch.stack(list(reversed(advantages))), torch.stack(list(reversed(returns)))

    @staticmethod
    def minibatches(
        sample_count: int,
        minibatch_size: int,
        epochs: int,
        generator: torch.Generator,
        device: torch.device,
    ):
        for _ in range(int(epochs)):
            order = torch.randperm(sample_count, generator=generator, device=device)
            for start in range(0, sample_count, int(minibatch_size)):
                yield order[start : start + int(minibatch_size)]


