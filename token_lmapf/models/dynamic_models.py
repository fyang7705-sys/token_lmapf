from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..core.constants import ACTION_TO_DELTA, NUM_ACTIONS, WAIT


@dataclass(frozen=True)
class DynamicTokenizerConfig:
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

    def __init__(self, config: DynamicTokenizerConfig):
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
        self, spatial: torch.Tensor, latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial_tokens = spatial.flatten(2).transpose(1, 2)
        if spatial_tokens.shape[1] != 9:
            raise ValueError(f"decoder requires exactly 9 visual tokens, got {spatial_tokens.shape[1]}")
        query = self.query_projection(latent)
        keys = self.key_projection(spatial_tokens)
        values = self.value_projection(spatial_tokens)
        weights = torch.softmax(
            torch.einsum("bh,bnh->bn", query, keys) / math.sqrt(keys.shape[-1]), dim=-1,
        )
        return torch.einsum("bn,bnh->bh", weights, values), weights

    def forward(self, spatial: torch.Tensor, low_state: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        visual, _ = self.spatial_attention(spatial, latent)
        feature = self.feature_norm(
            visual + self.low_projection(low_state) + self.latent_projection(latent)
        )
        return self.action_head(feature)


def coordination_labels(actions: torch.Tensor, lengths: torch.Tensor, goal_delta: torch.Tensor) -> torch.Tensor:
    """Derive weak dynamic modes: proceed, yield, detour, retreat, mixed."""

    batch, steps = actions.shape
    active = torch.arange(steps, device=actions.device)[None] < lengths[:, None]
    waits = ((actions == WAIT) & active).sum(1)
    deltas = torch.tensor(
        [ACTION_TO_DELTA[i] for i in range(NUM_ACTIONS)], device=actions.device, dtype=goal_delta.dtype
    )
    moves = deltas[actions.clamp(0, NUM_ACTIONS - 1)] * active[..., None]
    progress = (moves * goal_delta[:, None]).sum(-1)
    forward = (progress > 0).sum(1)
    backward = (progress < 0).sum(1)
    side = ((progress == 0) & (actions != WAIT) & active).sum(1)
    labels = torch.zeros(batch, dtype=torch.long, device=actions.device)
    labels = torch.where(waits * 2 >= lengths.clamp_min(1), 1, labels)
    labels = torch.where((side > 0) & (backward == 0) & (waits * 2 < lengths.clamp_min(1)), 2, labels)
    labels = torch.where(backward > forward, 3, labels)
    mixed = (waits > 0) & ((side > 0) | (backward > 0))
    return torch.where(mixed, 4, labels)


class DynamicDualVQVAE(nn.Module):
    """Dynamic deterministic recurrent intent tokenizer.

    The name is kept as the public checkpoint/API entry for the dynamic
    tokenizer path, but the implementation uses one deterministic latent only.
    """

    def __init__(self, config: DynamicTokenizerConfig):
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


@dataclass(frozen=True)
class DynamicPolicyConfig:
    architecture: str = "deterministic_spatial_policy"
    latent_dim: int = 32
    hidden_dim: int = 96
    planner_heads: int = 4
    planner_layers: int = 2
    planner_feedforward_dim: int = 384
    planner_dropout: float = 0.1
    latent_dropout: float = 0.1


class RecurrentDualTokenPolicy(nn.Module):
    def __init__(self, config: DynamicPolicyConfig):
        super().__init__()
        self.config = config
        self.shared_context = SharedRecurrentContext(config.hidden_dim)
        self.planner = SpatialIntentPlanner(
            config.hidden_dim, config.planner_heads, config.planner_layers,
            config.planner_feedforward_dim, config.planner_dropout,
        )
        self.latent_head = LatentHead(
            config.hidden_dim, config.latent_dim, config.latent_dropout,
        )
        # The stop head decides when the running token naturally ends
        # (label = decision-frame flag), replacing the legacy interrupt head.
        self.stop_head = nn.Linear(config.hidden_dim, 1)
        nn.init.constant_(self.stop_head.bias, 0.0)

    def forward(self, patch, goal_delta, dynamic, distance, hidden=None, return_state=False, context_sequence=None, burn_in=0, **_):
        del goal_delta  # goal information arrives through the patch/distance channels
        if context_sequence is not None:
            state = self.shared_context.unroll(context_sequence, hidden, burn_in)
            frame = context_sequence[:, -1]
            spatial = self.shared_context.backbone(frame)
        else:
            state, spatial = self.shared_context(patch, dynamic, distance, hidden)
        feature = self.planner(state, spatial)
        latent = self.latent_head(feature)
        if return_state:
            return latent, state, self.stop_head(state).squeeze(-1)
        return latent

    def checkpoint(self) -> dict:
        return {"architecture": self.config.architecture, "config": asdict(self.config), "state_dict": self.state_dict()}


def policy_from_tokenizer(
    tokenizer: DynamicDualVQVAE,
    dropout: float = 0.1,
) -> RecurrentDualTokenPolicy:
    del dropout  # structural dropout is inherited from the tokenizer planner
    config = DynamicPolicyConfig(
        latent_dim=tokenizer.config.latent_dim,
        hidden_dim=tokenizer.config.hidden_dim,
        planner_heads=tokenizer.config.planner_heads,
        planner_layers=tokenizer.config.planner_layers,
        planner_feedforward_dim=tokenizer.config.planner_feedforward_dim,
        planner_dropout=tokenizer.config.planner_dropout,
        latent_dropout=tokenizer.config.intent_dropout,
    )
    policy = RecurrentDualTokenPolicy(config)
    policy.shared_context.load_state_dict(tokenizer.shared_context.state_dict())
    policy.planner.load_state_dict(tokenizer.intent_encoder.spatial_planner.state_dict())
    policy.latent_head.load_state_dict(tokenizer.intent_encoder.latent_head.state_dict())
    return policy


class OnlineDualToken(nn.Module):
    """Online hierarchy with distinct policy and decoder visual encoders.

    ``GRU_H`` (copied from the supervised policy) predicts a continuous latent
    and token termination; ``GRU_L`` conditions tick-level decoding. Both GRUs
    run the whole episode and reset only at episode start.
    """

    def __init__(self, tokenizer: DynamicDualVQVAE, policy: RecurrentDualTokenPolicy):
        super().__init__()
        self.tokenizer_config = tokenizer.config
        self.policy_config = policy.config
        h = tokenizer.config.hidden_dim
        # High branch: visual features stay compatible with the supervised
        # policy that trained GRU_H and the latent head.
        self.policy_backbone = _copy_module(policy.shared_context.backbone)
        self.gru_h = _copy_module(policy.shared_context.gru)
        self.policy_planner = _copy_module(policy.planner)
        self.latent_head = _copy_module(policy.latent_head)
        # Low branch: visual features remain compatible with the tokenizer
        # decoder that executes a latent as primitive actions.
        self.decoder_backbone = _copy_module(tokenizer.shared_context.backbone)
        self.gru_l = nn.GRUCell(h, h)
        self.gru_l.load_state_dict(tokenizer.shared_context.gru.state_dict())
        # Decoder stack copied from the tokenizer.
        self.latent_decoder = _copy_module(tokenizer.latent_decoder)
        self.decoder_value_head = nn.Sequential(
            nn.Linear(h + tokenizer.config.latent_dim, h),
            nn.Tanh(),
            nn.Linear(h, 1),
        )
        # MAPPO centralized critic. The actor remains decentralized; this
        # head additionally receives a permutation-invariant summary of all
        # agents at the same environment tick. Keep decoder_value_head above
        # for loading pre-MAPPO checkpoints, but decoder RL no longer trains it.
        central_dim = 2 * h + tokenizer.config.latent_dim + 1
        self.centralized_value_head = nn.Sequential(
            nn.Linear(h + tokenizer.config.latent_dim + central_dim, h),
            nn.Tanh(),
            nn.Linear(h, 1),
        )
        self.policy_termination_head = _copy_module(policy.stop_head)

    # -- execution ---------------------------------------------------------

    def advance_context(
        self, patch: torch.Tensor, dynamic: torch.Tensor, distance: torch.Tensor,
        h: torch.Tensor | None = None, l: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance cheap per-tick state without running the policy planner."""
        visual_input = torch.cat((patch, dynamic, distance), 1)
        policy_spatial = self.policy_backbone(visual_input)
        decoder_spatial = self.decoder_backbone(visual_input)
        policy_pooled = policy_spatial.mean(dim=(2, 3))
        decoder_pooled = decoder_spatial.mean(dim=(2, 3))
        if h is None:
            h = torch.zeros_like(policy_pooled)
        if l is None:
            l = torch.zeros_like(decoder_pooled)
        h = self.gru_h(policy_pooled, h)
        l = self.gru_l(decoder_pooled, l)
        termination_logit = self.policy_termination_head(h).squeeze(-1)
        return termination_logit, h, l, policy_spatial, decoder_spatial

    def issue_latent(
        self, h: torch.Tensor, spatial: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run spatial planning only for rows issuing a deterministic token."""
        if rows is not None:
            h = h.index_select(0, rows)
            spatial = spatial.index_select(0, rows)
        feature = self.policy_planner(h, spatial)
        return self.latent_head(feature)

    def advance(
        self, patch: torch.Tensor, dynamic: torch.Tensor, distance: torch.Tensor,
        h: torch.Tensor | None = None, l: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compatibility wrapper; new deployment code uses ``advance_context``."""
        termination, h, l, policy_spatial, decoder_spatial = self.advance_context(
            patch, dynamic, distance, h, l,
        )
        latent = self.issue_latent(h, policy_spatial)
        return latent, termination, h, l, decoder_spatial

    def decode(
        self, spatial: torch.Tensor, latent: torch.Tensor, low_state: torch.Tensor,
    ) -> torch.Tensor:
        """One decoder step under the already-advanced low state.

        Returns tick-level action logits. Token termination is predicted from
        the policy-side GRU_H state by ``policy_termination_head``.
        """
        return self.latent_decoder(spatial, low_state, latent)

    def decoder_value(self, latent: torch.Tensor, low_state: torch.Tensor) -> torch.Tensor:
        return self.decoder_value_head(torch.cat((low_state, latent), dim=-1)).squeeze(-1)

    def centralized_decoder_context(
        self, latent: torch.Tensor, low_state: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast a permutation-invariant joint state to every agent."""
        if latent.ndim != 2 or low_state.ndim != 2 or latent.shape[0] != low_state.shape[0]:
            raise ValueError("centralized critic expects aligned [agents, features] tensors")
        count = int(latent.shape[0])
        if count <= 0:
            raise ValueError("centralized critic requires at least one agent")
        low_mean = low_state.mean(0)
        low_max = low_state.max(0).values
        latent_mean = latent.mean(0)
        density = low_state.new_tensor([math.log1p(count) / math.log(257.0)])
        context = torch.cat((low_mean, low_max, latent_mean, density), dim=-1)
        return context[None].expand(count, -1)

    def centralized_decoder_value(
        self,
        latent: torch.Tensor,
        low_state: torch.Tensor,
        centralized_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if centralized_context is None:
            centralized_context = self.centralized_decoder_context(latent, low_state)
        return self.centralized_value_head(torch.cat(
            (low_state, latent, centralized_context), dim=-1,
        )).squeeze(-1)

    # -- training ----------------------------------------------------------

    def checkpoint(self) -> dict:
        return {
            "architecture": "deterministic_spatial_online_dual", "tokenizer_config": asdict(self.tokenizer_config),
            "policy_config": asdict(self.policy_config), "state_dict": self.state_dict(),
        }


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
    """One-shot policy-RL successor of an action-IL online-dual model."""

    def __init__(
        self, source: OnlineDualToken, config: PolicyRLConfig, with_critic: bool = True,
    ):
        super().__init__()
        self.tokenizer_config = source.tokenizer_config
        self.policy_config = source.policy_config
        self.policy_rl_config = config
        hidden = int(source.tokenizer_config.hidden_dim)
        latent = int(source.tokenizer_config.latent_dim)

        self.policy_backbone = copy.deepcopy(source.policy_backbone)
        self.gru_h = copy.deepcopy(source.gru_h)
        self.policy_planner = copy.deepcopy(source.policy_planner)
        self.latent_head = copy.deepcopy(source.latent_head)
        self.decoder_backbone = copy.deepcopy(source.decoder_backbone)
        self.gru_l = copy.deepcopy(source.gru_l)
        self.latent_decoder = copy.deepcopy(source.latent_decoder)

        self.latent_std_head = nn.Linear(hidden, latent)
        nn.init.zeros_(self.latent_std_head.weight)
        ratio = (
            (config.latent_std_init - config.latent_std_min)
            / (config.latent_std_max - config.latent_std_min)
        )
        nn.init.constant_(self.latent_std_head.bias, math.log(ratio / (1.0 - ratio)))

        self.policy_termination_head = nn.Linear(hidden + latent + 1, 1)
        nn.init.zeros_(self.policy_termination_head.weight)
        with torch.no_grad():
            self.policy_termination_head.weight[:, :hidden].copy_(
                source.policy_termination_head.weight
            )
            self.policy_termination_head.bias.copy_(source.policy_termination_head.bias)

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
            "tokenizer_config": asdict(self.tokenizer_config),
            "policy_config": asdict(self.policy_config),
            "policy_rl_config": asdict(self.policy_rl_config),
            "state_dict": self.state_dict(),
        }


def _copy_module(module: nn.Module) -> nn.Module:
    """Deep copy preserving parameters and buffers (shares nothing)."""
    return copy.deepcopy(module)


def load_online_dual(
    path: str, device: torch.device | str = "cpu",
) -> tuple[OnlineDualToken, DynamicDualVQVAE]:
    """Load an online-dual checkpoint plus its frozen tokenizer twin.

    The tokenizer (intent encoder plus its lightweight decoder machinery)
    is rebuilt from the embedded config so oracle encoding can reuse it.
    Checkpoints written after the twin-weight fix carry the twin's own
    state_dict ("twin_state_dict"); older checkpoints fall back to a
    tokenizer_event.pt beside the checkpoint (the SFT source-run tokenizer
    the twin was copied from). Without either, the twin stays randomly
    initialized — the branch codes it produces are garbage, so the caller
    gets an explicit warning instead of silent garbage.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "deterministic_spatial_online_dual":
        raise ValueError(
            "expected a deterministic_spatial_online_dual checkpoint; incompatible online "
            "architectures are incompatible, retrain from the tokenizer"
        )
    if not any(key.startswith("policy_termination_head.") for key in checkpoint["state_dict"]):
        raise ValueError("online_dual checkpoint predates policy-side termination; rerun SFT")
    if not any(key.startswith("latent_head.projection.") for key in checkpoint["state_dict"]):
        raise ValueError("online_dual checkpoint has no deterministic latent head; rerun train-policy")
    tokenizer = DynamicDualVQVAE(DynamicTokenizerConfig(**checkpoint["tokenizer_config"]))
    policy = RecurrentDualTokenPolicy(DynamicPolicyConfig(**checkpoint["policy_config"]))
    system = OnlineDualToken(tokenizer, policy)
    system.load_state_dict(checkpoint["state_dict"], strict=True)
    _restore_twin_weights(tokenizer, checkpoint, path)
    return system.to(device).eval(), tokenizer.to(device).eval()


def migrate_policy_rl_source(
    old_path: str,
    new_path: str,
    config: PolicyRLConfig,
    device: torch.device | str = "cpu",
) -> tuple[PolicyRLToken, DynamicDualVQVAE]:
    """Convert exactly one action-IL checkpoint into the new policy-RL model."""
    checkpoint = torch.load(old_path, map_location=device, weights_only=True)
    tokenizer = DynamicDualVQVAE(DynamicTokenizerConfig(**checkpoint["tokenizer_config"]))
    tokenizer.load_state_dict(checkpoint["twin_state_dict"], strict=True)
    policy = RecurrentDualTokenPolicy(DynamicPolicyConfig(**checkpoint["policy_config"]))
    source = OnlineDualToken(tokenizer, policy)
    source.load_state_dict(checkpoint["state_dict"], strict=True)
    model = PolicyRLToken(source, config).to(device).eval()
    output = model.checkpoint()
    output["twin_state_dict"] = tokenizer.state_dict()
    torch.save(output, new_path)
    return model, tokenizer.to(device).eval()


def load_policy_rl_checkpoint(
    path: str,
    device: torch.device | str = "cpu",
    deployment: bool = False,
    load_twin: bool = True,
) -> tuple[PolicyRLToken, DynamicDualVQVAE | None]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = DynamicDualVQVAE(DynamicTokenizerConfig(**checkpoint["tokenizer_config"]))
    if load_twin:
        tokenizer.load_state_dict(checkpoint["twin_state_dict"], strict=True)
    policy = RecurrentDualTokenPolicy(DynamicPolicyConfig(**checkpoint["policy_config"]))
    source = OnlineDualToken(tokenizer, policy)
    model = PolicyRLToken(
        source, PolicyRLConfig(**checkpoint["policy_rl_config"]),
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


def _restore_twin_weights(
    tokenizer: DynamicDualVQVAE, checkpoint: dict, path: str, device: torch.device | str = "cpu",
) -> None:
    """Restore the frozen twin's weights (see load_online_dual).

    Priority: embedded ``twin_state_dict`` (checkpoints written after the
    fix) → ``tokenizer_event.pt`` next to the checkpoint (the SFT
    source-run tokenizer; same backfill as load_dynamic_tokenizer for
    pre-online-learning checkpoints that lack the low GRU) → explicit
    warning that the twin stays random.
    """
    weights = checkpoint.get("twin_state_dict")
    if weights is None:
        import os
        external = os.path.join(os.path.dirname(str(path)), "tokenizer_event.pt")
        if not os.path.exists(external):
            raise ValueError(f"no twin_state_dict in {path} and no tokenizer_event.pt beside it")
        external_checkpoint = torch.load(external, map_location=device, weights_only=True)
        if external_checkpoint.get("architecture") != "deterministic_spatial_tokenizer":
            raise ValueError(f"expected a freshly trained deterministic tokenizer: {external}")
        weights = external_checkpoint["state_dict"]
    tokenizer.load_state_dict(weights, strict=True)


def load_dynamic_tokenizer(path: str, device: torch.device | str = "cpu") -> DynamicDualVQVAE:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "deterministic_spatial_tokenizer":
        raise ValueError(
            "expected a deterministic_spatial_tokenizer checkpoint; incompatible tokenizer "
            "decoders are incompatible and must be retrained"
        )
    model = DynamicDualVQVAE(DynamicTokenizerConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()
def load_dynamic_policy(path: str, device: torch.device | str = "cpu") -> RecurrentDualTokenPolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "deterministic_spatial_policy":
        raise ValueError(
            "expected a deterministic_spatial_policy checkpoint; incompatible "
            "policies have no issuance planner, rerun train-policy"
        )
    state_dict = checkpoint.get("state_dict", {})
    if not any(key.startswith("latent_head.projection.") for key in state_dict):
        raise ValueError("policy checkpoint has no deterministic latent head; rerun train-policy")
    model = RecurrentDualTokenPolicy(DynamicPolicyConfig(**checkpoint["config"]))
    model.load_state_dict(state_dict)
    return model.to(device).eval()
