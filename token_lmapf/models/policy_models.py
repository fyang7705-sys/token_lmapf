from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer_models import (
    ConditionalAutoencoder,
    ConditionalAutoencoderConfig,
)


@dataclass(frozen=True)
class PolicyRLConfig:
    latent_std_min: float = 0.001
    latent_std_init: float = 0.005
    latent_std_max: float = 0.02
    token_cap: int = 10

    def __post_init__(self) -> None:
        if not 0.0 < self.latent_std_min < self.latent_std_init < self.latent_std_max:
            raise ValueError(
                "policy_rl latent stds must satisfy 0 < min < init < max"
            )
        if self.token_cap <= 0:
            raise ValueError("policy_rl token_cap must be positive")


class PolicyRLToken(nn.Module):
    """Unified train-policy, decoder-RL, policy-RL, and deployment model."""

    def __init__(
        self, tokenizer: ConditionalAutoencoder, config: PolicyRLConfig, with_critic: bool = True,
    ):
        super().__init__()
        self.tokenizer_config = tokenizer.config
        self.policy_rl_config = config
        hidden = int(tokenizer.config.hidden_dim)
        latent = int(tokenizer.config.latent_dim)

        self.policy_backbone = copy.deepcopy(tokenizer.shared_context.backbone)
        self.gru_h = copy.deepcopy(tokenizer.shared_context.gru)
        self.policy_planner = copy.deepcopy(tokenizer.intent_encoder.spatial_planner)
        self.latent_head = copy.deepcopy(tokenizer.intent_encoder.latent_head)
        self.decoder_backbone = copy.deepcopy(tokenizer.shared_context.backbone)
        self.gru_l = copy.deepcopy(tokenizer.shared_context.gru)
        self.latent_decoder = copy.deepcopy(tokenizer.latent_decoder)
        central_dim = 2 * hidden + latent + 1
        self.centralized_value_head = nn.Sequential(
            nn.Linear(hidden + latent + central_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        self.latent_std_head = nn.Linear(hidden, latent)
        nn.init.zeros_(self.latent_std_head.weight)
        ratio = (
            (config.latent_std_init - config.latent_std_min)
            / (config.latent_std_max - config.latent_std_min)
        )
        nn.init.constant_(self.latent_std_head.bias, math.log(ratio / (1.0 - ratio)))

        self.policy_termination_head = nn.Linear(hidden + latent + 1, 1)
        nn.init.zeros_(self.policy_termination_head.weight)
        nn.init.zeros_(self.policy_termination_head.bias)

        if with_critic:
            tuple_dim = hidden + latent + 1 + 2 + 2 + 3
            self.policy_critic_tuple = nn.Sequential(
                nn.Linear(tuple_dim, 128), nn.ReLU(),
                nn.Linear(128, 96), nn.ReLU(),
            )
            self.policy_value_head = nn.Sequential(
                nn.Linear(hidden + 96 + 96 + 2, 128), nn.ReLU(),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1),
            )

    def advance_context(
        self, patch: torch.Tensor, dynamic: torch.Tensor, distance: torch.Tensor,
        h: torch.Tensor | None = None, l: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        visual_input = torch.cat((patch, dynamic, distance), 1)
        policy_spatial = self.policy_backbone(visual_input)
        decoder_spatial = self.decoder_backbone(visual_input)
        policy_pooled = policy_spatial.mean(dim=(2, 3))
        decoder_pooled = decoder_spatial.mean(dim=(2, 3))
        h = self.gru_h(policy_pooled, torch.zeros_like(policy_pooled) if h is None else h)
        l = self.gru_l(decoder_pooled, torch.zeros_like(decoder_pooled) if l is None else l)
        return h, l, policy_spatial, decoder_spatial

    def unroll_policy(
        self, frames: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the exact policy backbone and GRU_H over complete sequences."""
        batch, ticks = frames.shape[:2]
        flat_spatial = self.policy_backbone(frames.reshape(-1, *frames.shape[2:]))
        spatial = flat_spatial.view(batch, ticks, *flat_spatial.shape[1:])
        pooled = spatial.mean(dim=(3, 4))
        state = torch.zeros(batch, pooled.shape[-1], device=frames.device, dtype=pooled.dtype)
        states = []
        for tick in range(ticks):
            state = self.gru_h(pooled[:, tick], state)
            states.append(state)
        return torch.stack(states, 1), spatial

    def issue_latent(
        self, h: torch.Tensor, spatial: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if rows is not None:
            h = h.index_select(0, rows)
            spatial = spatial.index_select(0, rows)
        return self.latent_head(self.policy_planner(h, spatial))

    def issue_latent_stats(
        self, h: torch.Tensor, spatial: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if rows is not None:
            h = h.index_select(0, rows)
            spatial = spatial.index_select(0, rows)
        mean = self.issue_latent(h, spatial)
        cfg = self.policy_rl_config
        std = cfg.latent_std_min + (
            cfg.latent_std_max - cfg.latent_std_min
        ) * torch.sigmoid(self.latent_std_head(h))
        return mean, std

    def termination_logits(
        self, h: torch.Tensor, active_latent: torch.Tensor, normalized_age: torch.Tensor,
    ) -> torch.Tensor:
        hidden = int(self.tokenizer_config.hidden_dim)
        base = F.linear(
            h, self.policy_termination_head.weight[:, :hidden],
            self.policy_termination_head.bias,
        )
        lifecycle = torch.cat((active_latent, normalized_age.unsqueeze(-1)), dim=-1)
        extra = F.linear(
            lifecycle, self.policy_termination_head.weight[:, hidden:], None,
        )
        return (base + extra).squeeze(-1)

    def decode(
        self, spatial: torch.Tensor, latent: torch.Tensor, low_state: torch.Tensor,
    ) -> torch.Tensor:
        return self.latent_decoder(spatial, low_state, latent)

    def centralized_decoder_context(
        self, latent: torch.Tensor, low_state: torch.Tensor,
    ) -> torch.Tensor:
        if latent.ndim != 2 or low_state.ndim != 2 or latent.shape[0] != low_state.shape[0]:
            raise ValueError("centralized critic expects aligned [agents, features] tensors")
        count = int(latent.shape[0])
        if count <= 0:
            raise ValueError("centralized critic requires at least one agent")
        context = torch.cat((
            low_state.mean(0), low_state.max(0).values, latent.mean(0),
            low_state.new_tensor([math.log1p(count) / math.log(257.0)]),
        ), dim=-1)
        return context[None].expand(count, -1)

    def centralized_decoder_value(
        self, latent: torch.Tensor, low_state: torch.Tensor,
        centralized_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if centralized_context is None:
            centralized_context = self.centralized_decoder_context(latent, low_state)
        return self.centralized_value_head(torch.cat(
            (low_state, latent, centralized_context), dim=-1,
        )).squeeze(-1)

    def policy_value(
        self,
        focal_hidden: torch.Tensor,
        agent_tuples: torch.Tensor,
        mask: torch.Tensor,
        remaining_time: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.policy_critic_tuple(agent_tuples)
        valid = mask.unsqueeze(-1).to(encoded.dtype)
        pooled_mean = (encoded * valid).sum(-2) / valid.sum(-2).clamp_min(1.0)
        pooled_max = encoded.masked_fill(~mask.unsqueeze(-1), -torch.inf).max(-2).values
        agent_count = mask.sum(-1).to(encoded.dtype)
        density = torch.log(agent_count.clamp_min(1.0)).unsqueeze(-1)
        value_input = torch.cat(
            (focal_hidden, pooled_mean, pooled_max, density, remaining_time.unsqueeze(-1)),
            dim=-1,
        )
        return self.policy_value_head(value_input).squeeze(-1)

    def checkpoint(self) -> dict:
        return {
            "architecture": "deterministic_spatial_online_dual",
            "tokenizer_config": asdict(self.tokenizer_config),
            "policy_rl_config": asdict(self.policy_rl_config),
            "state_dict": self.state_dict(),
        }


def load_policy_rl_checkpoint(
    path: str,
    device: torch.device | str = "cpu",
    deployment: bool = False,
    load_twin: bool = True,
) -> tuple[PolicyRLToken, ConditionalAutoencoder | None]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("architecture") != "deterministic_spatial_online_dual"
        or "policy_rl_config" not in checkpoint
    ):
        raise ValueError(
            f"expected unified PolicyRLToken checkpoint: {path}; rerun train-policy"
        )
    tokenizer = ConditionalAutoencoder(ConditionalAutoencoderConfig(**checkpoint["tokenizer_config"]))
    tokenizer.load_state_dict(checkpoint["twin_state_dict"], strict=True)
    policy_rl_config = PolicyRLConfig(**checkpoint["policy_rl_config"])
    model = PolicyRLToken(
        tokenizer, policy_rl_config,
        with_critic=not deployment,
    )
    state_dict = checkpoint["state_dict"]
    if deployment:
        state_dict = {
            name: value for name, value in state_dict.items()
            if not name.startswith(("policy_critic_tuple.", "policy_value_head."))
        }
    model.load_state_dict(state_dict, strict=True)
    twin = tokenizer.to(device).eval() if load_twin else None
    return model.to(device).eval(), twin
