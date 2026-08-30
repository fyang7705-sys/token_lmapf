from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..core.constants import NUM_ACTIONS


@dataclass(frozen=True)
class ConditionalAutoencoderConfig:
    """Deterministic continuous-latent recurrent tokenizer."""

    architecture: str = "deterministic_spatial_tokenizer"
    hidden_dim: int = 96
    max_len: int = 10
    reconstruction_weight: float = 1.0
    token_margin_weight: float = 0.5
    token_margin: float = 0.25
    intent_heads: int = 4
    intent_layers: int = 2
    intent_feedforward_dim: int = 384
    intent_dropout: float = 0.1
    planner_heads: int = 4
    planner_layers: int = 2
    planner_feedforward_dim: int = 384
    planner_dropout: float = 0.1
    latent_dim: int = 32
    action_embedding_dim: int = 32


class SharedRecurrentContext(nn.Module):
    """Follower-style current-frame perception plus one persistent GRU state."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1), nn.ReLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(96, hidden_dim, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(
        self,
        patch: torch.Tensor,
        dynamic: torch.Tensor,
        distance: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.backbone(torch.cat((patch, dynamic, distance), dim=1))
        pooled = spatial.mean(dim=(2, 3))
        if hidden is None:
            hidden = torch.zeros_like(pooled)
        return self.gru(pooled, hidden), spatial

    def unroll(
        self, frames: torch.Tensor, hidden: torch.Tensor | None = None, burn_in: int = 0,
        return_states: bool = False, return_spatial: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Unroll [B,T,3,H,W]; burn-in initializes state without a long graph.

        With ``return_states`` also returns the per-tick states [B,T,H].
        """
        state = hidden
        states: list[torch.Tensor] = []
        spatial_features: list[torch.Tensor] = []
        for tick in range(frames.shape[1]):
            frame = frames[:, tick]
            if tick < burn_in:
                with torch.no_grad():
                    state, spatial = self(frame[:, :1], frame[:, 1:2], frame[:, 2:3], state)
                state = state.detach()
            else:
                state, spatial = self(frame[:, :1], frame[:, 1:2], frame[:, 2:3], state)
            states.append(state)
            if return_spatial:
                spatial_features.append(spatial)
        if state is None:
            raise ValueError("context sequence must contain at least one frame")
        if return_states and return_spatial:
            return state, torch.stack(states, 1), torch.stack(spatial_features, 1)
        if return_states:
            return state, torch.stack(states, 1)
        if return_spatial:
            return state, torch.stack(spatial_features, 1)
        return state


class SpatialIntentPlanner(nn.Module):
    """Shared policy/tokenizer spatial planner over exactly 3x3 visual tokens."""

    def __init__(
        self, hidden_dim: int, heads: int, layers: int,
        feedforward_dim: int, dropout: float,
    ):
        super().__init__()
        self.intent_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.context_projection = nn.Linear(hidden_dim, hidden_dim)
        self.memory_projection = nn.Linear(hidden_dim, hidden_dim)
        self.spatial_position = nn.Parameter(torch.randn(1, 9, hidden_dim) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=feedforward_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.cross_transformer = nn.TransformerDecoder(layer, layers)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, context: torch.Tensor, spatial: torch.Tensor,
        query_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = spatial.flatten(2).transpose(1, 2)
        if tokens.shape[1] != 9:
            raise ValueError(f"spatial planner requires exactly 9 visual tokens, got {tokens.shape[1]}")
        memory = self.memory_projection(tokens) + self.spatial_position
        query = self.intent_query.expand(context.shape[0], -1, -1)
        query = query + self.context_projection(context)[:, None]
        if query_bias is not None:
            if query_bias.shape != context.shape:
                raise ValueError("planner query bias must match the context shape")
            query = query + query_bias[:, None]
        planned = self.cross_transformer(query, memory)[:, 0]
        return self.output_norm(context + 0.1 * self.output_projection(planned))


class LatentHead(nn.Module):
    """Common deterministic tokenizer/policy latent projection."""

    def __init__(self, hidden_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.projection(feature)


class ACTIntentEncoder(nn.Module):
    """Spatial ACT intent encoder z(context, 3x3 vision, action chunk).

    An action-only Transformer summarizes the expert chunk into an intent
    query bias. The same planner class used by the policy then reads the
    decision-frame spatial tokens. The decoder consumes the deterministic
    continuous latent directly; no stochastic or vector-quantized head remains.
    """

    def __init__(self, config: ConditionalAutoencoderConfig):
        super().__init__()
        self.latent_dim = int(config.latent_dim)
        h = int(config.hidden_dim)
        action_dim = int(config.action_embedding_dim)
        self.action_embedding = nn.Embedding(NUM_ACTIONS, action_dim)
        self.action_projection = nn.Linear(action_dim, h)
        self.intent_token = nn.Parameter(torch.zeros(1, 1, h))
        self.position_embedding = nn.Parameter(torch.zeros(1, config.max_len + 1, h))
        layer = nn.TransformerEncoderLayer(
            h, config.intent_heads, config.intent_feedforward_dim,
            config.intent_dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            layer, int(config.intent_layers), enable_nested_tensor=False,
        )
        self.action_norm = nn.LayerNorm(h)
        self.spatial_planner = SpatialIntentPlanner(
            h, config.planner_heads, config.planner_layers,
            config.planner_feedforward_dim, config.planner_dropout,
        )
        self.latent_head = LatentHead(
            h, self.latent_dim, config.intent_dropout,
        )
        nn.init.normal_(self.intent_token, std=0.02)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(
        self, context: torch.Tensor, spatial: torch.Tensor,
        actions: torch.Tensor, lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Return one deterministic latent for an expert action chunk.

        ``context`` and ``spatial`` are the causal decision state and its 3x3
        visual tokens. Actions are the padded expert future chunk [B,T].
        """
        batch, steps = actions.shape
        if steps + 1 > self.position_embedding.shape[1]:
            raise ValueError(
                f"action chunk length {steps} exceeds configured max_len "
                f"{self.position_embedding.shape[1] - 1}"
        )
        intent = self.intent_token.expand(batch, -1, -1)
        action_tokens = self.action_projection(
            self.action_embedding(actions.clamp(0, NUM_ACTIONS - 1))
        )
        tokens = torch.cat((intent, action_tokens), 1)
        tokens = tokens + self.position_embedding[:, : steps + 1]
        valid = torch.arange(steps, device=actions.device)[None] < lengths[:, None].clamp_min(0)
        padding = torch.cat((torch.zeros(
            batch, 1, dtype=torch.bool, device=actions.device,
        ), ~valid), 1)
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        action_intent = self.action_norm(encoded[:, 0])
        posterior_feature = self.spatial_planner(context, spatial, action_intent)
        return self.latent_head(posterior_feature)


class LatentActionDecoder(nn.Module):
    """Lightweight single-query spatial reader used on every environment tick."""

    def __init__(self, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.query_projection = nn.Linear(latent_dim, hidden_dim)
        self.key_projection = nn.Linear(hidden_dim, hidden_dim)
        self.value_projection = nn.Linear(hidden_dim, hidden_dim)
        self.low_projection = nn.Linear(hidden_dim, hidden_dim)
        self.latent_projection = nn.Linear(latent_dim, hidden_dim)
        self.feature_norm = nn.LayerNorm(hidden_dim)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, NUM_ACTIONS),
        )

    def spatial_attention(
        self, spatial: torch.Tensor, low_state: torch.Tensor, latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial_tokens = spatial.flatten(2).transpose(1, 2)
        if spatial_tokens.shape[1] != 9:
            raise ValueError(f"decoder requires exactly 9 visual tokens, got {spatial_tokens.shape[1]}")
        state_token = self.low_projection(low_state).unsqueeze(1)
        context_tokens = torch.cat((spatial_tokens, state_token), dim=1)
        query = self.query_projection(latent)
        keys = self.key_projection(context_tokens)
        values = self.value_projection(context_tokens)
        weights = torch.softmax(
            torch.einsum("bh,bnh->bn", query, keys) / math.sqrt(keys.shape[-1]), dim=-1,
        )
        return torch.einsum("bn,bnh->bh", weights, values), weights

    def forward(self, spatial: torch.Tensor, low_state: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        visual, _ = self.spatial_attention(spatial, low_state, latent)
        feature = self.feature_norm(
            visual + self.latent_projection(latent)
        )
        return self.action_head(feature)


class ConditionalAutoencoder(nn.Module):
    """Recurrent conditional autoencoder used as the tokenizer."""

    def __init__(self, config: ConditionalAutoencoderConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.shared_context = SharedRecurrentContext(h)
        self.intent_encoder = ACTIntentEncoder(config)
        self.latent_decoder = LatentActionDecoder(
            hidden_dim=h, latent_dim=config.latent_dim,
        )
        self.low_level_gru = nn.GRUCell(h, h)
        self.low_level_gru.load_state_dict(self.shared_context.gru.state_dict())
        self.termination_head = nn.Linear(h, 1)
        nn.init.constant_(self.termination_head.bias, -1.0)

    def encode(
        self, patch: torch.Tensor, distance: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor,
        dynamic: torch.Tensor | None = None, recurrent_hidden: torch.Tensor | None = None,
        context_sequence: torch.Tensor | None = None, burn_in: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_latent(
            patch, distance, actions, lengths, dynamic=dynamic,
            recurrent_hidden=recurrent_hidden, context_sequence=context_sequence,
            burn_in=burn_in,
        )

    def encode_latent(
        self, patch: torch.Tensor, distance: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor,
        dynamic: torch.Tensor | None = None, recurrent_hidden: torch.Tensor | None = None,
        context_sequence: torch.Tensor | None = None, burn_in: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic ``(latent, context)`` for an expert segment."""
        if dynamic is None:
            dynamic = torch.zeros_like(patch)
        if context_sequence is not None:
            context, spatial_sequence = self.shared_context.unroll(
                context_sequence, recurrent_hidden, burn_in, return_spatial=True,
            )
            spatial = spatial_sequence[:, -1]
        else:
            context, spatial = self.shared_context(
                patch, dynamic, distance, recurrent_hidden,
            )
        latent = self.intent_encoder(context, spatial, actions, lengths)
        return latent, context

    def decode_step(
        self, patch: torch.Tensor, distance: torch.Tensor, latent: torch.Tensor,
        dynamic: torch.Tensor | None = None,
        recurrent_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One-step decode conditioned on the current frame, state, and latent."""
        if dynamic is None:
            dynamic = torch.zeros_like(patch)
        if recurrent_context is None:
            recurrent_context, spatial = self.shared_context(patch, dynamic, distance)
        else:
            spatial = self.shared_context.backbone(torch.cat((patch, dynamic, distance), 1))
        return self.latent_decoder(spatial, recurrent_context, latent)

    def decode_step_online(
        self, patch: torch.Tensor, dynamic: torch.Tensor, distance: torch.Tensor,
        latent: torch.Tensor, low_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One online step under the low-level GRU (docs/onlineML.md).

        Advances ``low_state`` with the pooled feature of the current frame,
        then decodes with ``D(h^L_t, F_t, z_t)`` and returns
        ``(action_logits, termination_logit, low_state_next)``. The
        termination logit answers "does the running token end after this
        action"; training uses plain BCE with labels at the last action of
        each expert segment (no pos_weight — the rebalanced optimum sits on
        the 0.5 threshold and fires a stop nearly every tick, halving
        throughput). Both GRUs reset only at episode start.
        """
        spatial = self.shared_context.backbone(torch.cat((patch, dynamic, distance), 1))
        pooled = spatial.mean(dim=(2, 3))
        low_state = self.low_level_gru(pooled, low_state)
        action_logits = self.latent_decoder(spatial, low_state, latent)
        termination_logit = self.termination_head(low_state).squeeze(-1)
        return action_logits, termination_logit, low_state

    def decode_steps(
        self, frames: torch.Tensor, states: torch.Tensor, latent: torch.Tensor,
    ) -> torch.Tensor:
        """Decode D independent steps in one forward: [B,D,3,H,W] + [B,D,H] -> [B,D,NUM_ACTIONS].

        Each step is an independent single-query decode conditioned on that
        step's frame and GRU state; steps do not autoregress on each other.
        """
        batch, steps = frames.shape[:2]
        flat_frames = frames.reshape(batch * steps, *frames.shape[2:])
        flat_states = states.reshape(batch * steps, states.shape[-1])
        flat_latent = latent.unsqueeze(1).expand(batch, steps, -1).reshape(batch * steps, -1)
        spatial = self.shared_context.backbone(flat_frames)
        logits = self.latent_decoder(spatial, flat_states, flat_latent)
        return logits.reshape(batch, steps, -1)

    def _reconstruction(self, logits: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor):
        mask = torch.arange(logits.shape[1], device=actions.device)[None] < lengths[:, None]
        targets = actions.masked_fill(~mask, -100)
        action_loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        return action_loss, targets

    def forward(
        self, patch: torch.Tensor, distance: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor,
        semantics: torch.Tensor | None = None, *, dynamic: torch.Tensor | None = None,
        decode_frames: torch.Tensor | None = None,
        goal_delta: torch.Tensor | None = None, quantize: bool = True, compute_safety: bool = False,
        recurrent_hidden: torch.Tensor | None = None,
        context_sequence: torch.Tensor | None = None, burn_in: int = 0,
    ) -> dict[str, torch.Tensor]:
        del compute_safety
        dynamic = torch.zeros_like(patch) if dynamic is None else dynamic
        del semantics, goal_delta
        if decode_frames is None:
            # Safety net for callers without a frame stack: repeat the decision
            # frame so the reconstruction mask still spans max_len steps.
            decode_frames = torch.stack((patch[:, 0], dynamic[:, 0], distance[:, 0]), 1)[:, None].expand(
                -1, actions.shape[1], -1, -1, -1
            )
        # Unroll the shared context once over history plus decode frames.
        # decode_frames[0] is the decision frame already present as the last
        # context frame, so it is skipped when both are provided.
        sequence = (
            decode_frames
            if context_sequence is None
            else torch.cat((context_sequence, decode_frames[:, 1:]), 1)
        )
        _, states, spatial_sequence = self.shared_context.unroll(
            sequence, recurrent_hidden, burn_in,
            return_states=True, return_spatial=True,
        )
        offset = 0 if context_sequence is None else context_sequence.shape[1] - 1
        context = states[:, offset]
        decision_spatial = spatial_sequence[:, offset]
        latent = self.intent_encoder(context, decision_spatial, actions, lengths)
        del quantize
        decode_states = states[:, offset : offset + decode_frames.shape[1]]
        logits = self.decode_steps(decode_frames, decode_states, latent)
        reconstruction, targets = self._reconstruction(logits, actions, lengths)

        # Swap the continuous latent while keeping state fixed. Correct latents
        # must beat counterfactual reconstructions by a configurable margin.
        fallback = torch.roll(torch.arange(patch.shape[0], device=patch.device), 1)
        negative_logits = self.decode_steps(decode_frames, decode_states, latent[fallback])
        negative = self._reconstruction(negative_logits, actions, lengths)[0]
        margin_loss = F.relu(self.config.token_margin + reconstruction - negative)
        loss = (
            self.config.reconstruction_weight * reconstruction
            + self.config.token_margin_weight * margin_loss
        )
        zero = loss.new_zeros(())
        return {
            "loss": loss, "reconstruction_loss": reconstruction,
            "token_margin_loss": margin_loss,
            "true_vs_swap_gap": negative - reconstruction,
            "negative_logits": negative_logits,
            "logits": logits, "targets": targets,
            "latent": latent,
            "static_safety_loss": zero, "rollout_static_safety_loss": zero, "unsafe_action_margin_loss": zero,
        }

    def checkpoint(self) -> dict:
        return {"architecture": self.config.architecture, "config": asdict(self.config), "state_dict": self.state_dict()}


def load_tokenizer(path: str, device: torch.device | str = "cpu") -> ConditionalAutoencoder:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "deterministic_spatial_tokenizer":
        raise ValueError("expected a deterministic_spatial_tokenizer checkpoint")
    model = ConditionalAutoencoder(ConditionalAutoencoderConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()
