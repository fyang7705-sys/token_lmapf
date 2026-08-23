from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .constants import ACTION_TO_DELTA, NUM_ACTIONS, WAIT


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


def persistent_issued_latents(
    candidate_latents: torch.Tensor,
    termination_logits: torch.Tensor,
    covered: torch.Tensor,
    stop_threshold: float,
) -> torch.Tensor:
    """Hold an issued deterministic token until pre-action renewal."""
    batch, ticks = covered.shape
    active_rows: list[torch.Tensor] = []
    for batch_index in range(batch):
        active = None
        row: list[torch.Tensor] = []
        for tick in range(ticks):
            candidate = candidate_latents[batch_index, tick]
            if not bool(covered[batch_index, tick]):
                row.append(candidate * 0.0)
                continue
            if active is None:
                active = candidate
            else:
                probability = torch.sigmoid(termination_logits[batch_index, tick])
                hard = (probability >= float(stop_threshold)).to(probability.dtype)
                gate = hard + probability - probability.detach()
                active = gate * candidate + (1.0 - gate) * active
            row.append(active)
        active_rows.append(torch.stack(row, 0))
    return torch.stack(active_rows, 0)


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

    def unroll(
        self, frames: torch.Tensor, latents: torch.Tensor, actions: torch.Tensor,
        termination: torch.Tensor, covered: torch.Tensor, segment_starts: torch.Tensor,
        init_h: torch.Tensor | None = None, init_l: torch.Tensor | None = None,
        burn_in: int = 0, action_loss_weight: float = 1.0, termination_weight: float = 1.0,
        decode_latents: str = "labels",
        return_action_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Full-sequence unroll for SFT/online imitation.

        ``frames`` [B,T,3,H,W]; ``latents`` [B,T,Z] teacher-forced segment latents;
        ``actions`` [B,T] expert actions; ``termination`` [B,T] float labels
        (1 at the last action of each segment); ``covered`` [B,T] bool ticks
        inside expert segments; ``segment_starts`` [B,T] bool ticks where a
        segment begins (latent regression is supervised there). Both GRUs advance over
        the whole sequence; the decoder decodes every covered tick
        (independent lightweight single-query spatial reads over the covered
        flat batch).

        ``decode_latents`` controls decoder conditioning: ``labels`` uses
        expert tokenizer latents, ``policy`` uses the policy latent, ``zero``
        blanks the latent, ``random`` uses N(0,I), ``mixed`` samples among
        labels/policy/random, and ``robust`` mixes expert, policy, and small
        expert-latent perturbations.
        """
        batch, ticks = frames.shape[:2]
        flat_frames = frames.reshape(batch * ticks, *frames.shape[2:])
        policy_spatial = self.policy_backbone(flat_frames)
        decoder_spatial = self.decoder_backbone(flat_frames)
        policy_pooled = policy_spatial.mean(dim=(2, 3)).view(batch, ticks, -1)
        policy_spatial = policy_spatial.view(batch, ticks, *policy_spatial.shape[1:])
        decoder_pooled = decoder_spatial.mean(dim=(2, 3)).view(batch, ticks, -1)
        decoder_spatial = decoder_spatial.view(
            batch, ticks, *decoder_spatial.shape[1:]
        )
        if init_h is None:
            init_h = torch.zeros(batch, self.tokenizer_config.hidden_dim, device=frames.device)
        if init_l is None:
            init_l = torch.zeros(batch, self.tokenizer_config.hidden_dim, device=frames.device)
        h, l = init_h, init_l
        h_states: list[torch.Tensor] = []
        l_states: list[torch.Tensor] = []
        for tick in range(ticks):
            if tick < burn_in:
                with torch.no_grad():
                    h = self.gru_h(policy_pooled[:, tick], h.detach())
                    l = self.gru_l(decoder_pooled[:, tick], l.detach())
                h = h.detach(); l = l.detach()
            else:
                h = self.gru_h(policy_pooled[:, tick], h)
                l = self.gru_l(decoder_pooled[:, tick], l)
            h_states.append(h)
            l_states.append(l)
        h_states = torch.stack(h_states, 1)
        l_states = torch.stack(l_states, 1)

        covered_flat = covered.reshape(-1)
        rows = torch.nonzero(covered_flat).squeeze(-1)
        action_loss = termination_loss = termination_accuracy = termination_total = covered_count = 0
        action_accuracy = 0
        action_logits = None
        term_logits = torch.empty(0, device=frames.device)
        if len(rows):
            label_source = latents.reshape(batch * ticks, -1)
            state = h_states.reshape(batch * ticks, -1)
            policy_latent = self.issue_latent(
                state, policy_spatial.reshape(batch * ticks, *policy_spatial.shape[2:]),
            )
            policy_source = policy_latent.detach()
            zero_source = torch.zeros_like(label_source)
            random_source = torch.randn_like(label_source)
            decode_source = torch.zeros_like(label_source)
            use_token_frozen = decode_latents.endswith("_token")
            base_decode_latents = decode_latents[:-6] if use_token_frozen else decode_latents
            if base_decode_latents == "labels":
                decode_source = label_source
            elif base_decode_latents == "policy":
                decode_source = policy_source
            elif base_decode_latents == "zero":
                decode_source = zero_source
            elif base_decode_latents == "random":
                decode_source = random_source
            elif base_decode_latents == "mixed":
                choice = torch.randint(3, (label_source.shape[0],), device=label_source.device)
                decode_source = torch.where(choice[:, None] == 0, label_source, torch.where(
                    choice[:, None] == 1, policy_source, random_source,
                ))
            elif base_decode_latents == "robust":
                draw = torch.rand(label_source.shape[0], device=label_source.device)
                perturb_scale = float(getattr(self, "robust_latent_noise_std", 0.05))
                perturbed_source = label_source + perturb_scale * torch.randn_like(label_source)
                decode_source = torch.where(draw[:, None] < 0.5, label_source, torch.where(
                    draw[:, None] < 0.8, policy_source, perturbed_source,
                ))
            else:
                raise ValueError(f"unsupported decode_latents={decode_latents!r}")
            if use_token_frozen:
                for batch_index in range(batch):
                    active = None
                    for tick in range(ticks):
                        if bool(segment_starts[batch_index, tick]):
                            flat_index = batch_index * ticks + tick
                            active = decode_source[flat_index].clone()
                        if bool(covered[batch_index, tick]) and active is not None:
                            decode_source[batch_index * ticks + tick] = active
                        if bool(termination[batch_index, tick]) and bool(covered[batch_index, tick]):
                            active = None
            action_logits = self.decode(
                decoder_spatial.reshape(
                    batch * ticks, *decoder_spatial.shape[2:]
                ).index_select(0, rows),
                decode_source.index_select(0, rows),
                l_states.reshape(batch * ticks, -1).index_select(0, rows),
            )
            action_targets = actions.reshape(-1)[rows]
            action_loss = F.cross_entropy(action_logits, action_targets)
            action_accuracy = (action_logits.argmax(-1) == action_targets).float().mean()
            term_targets = termination.reshape(-1)[rows]
            term_logits = self.policy_termination_head(
                h_states.reshape(batch * ticks, -1).index_select(0, rows)
            ).squeeze(-1)
            termination_loss = F.binary_cross_entropy_with_logits(term_logits, term_targets)
            termination_accuracy = ((term_logits > 0) == (term_targets > 0.5)).float().mean()
            termination_total = len(term_targets)
            covered_count = len(rows)

        starts_flat = segment_starts.reshape(-1)
        start_rows = torch.nonzero(starts_flat).squeeze(-1)
        high_loss = high_accuracy = start_count = 0
        if len(start_rows):
            state = h_states.reshape(batch * ticks, -1).index_select(0, start_rows)
            start_spatial = policy_spatial.reshape(
                batch * ticks, *policy_spatial.shape[2:]
            ).index_select(0, start_rows)
            predicted_latent = self.issue_latent(state, start_spatial)
            targets = latents.reshape(batch * ticks, -1).index_select(0, start_rows)
            high_loss = F.mse_loss(predicted_latent, targets)
            high_accuracy = F.cosine_similarity(predicted_latent, targets, dim=-1).mean()
            start_count = len(start_rows)
        result = {
            "high_loss": high_loss, "action_loss": action_loss, "termination_loss": termination_loss,
            "loss": high_loss + action_loss_weight * action_loss + termination_weight * termination_loss,
            "policy_termination_loss": termination_loss,
            "termination_accuracy": termination_accuracy, "high_accuracy": high_accuracy,
            "policy_termination_accuracy": termination_accuracy,
            "action_accuracy": action_accuracy,
            "termination_total": termination_total, "covered_count": covered_count, "start_count": start_count,
            "policy_termination_positive_rate": (
                (torch.sigmoid(term_logits) > 0.5).float().mean() if len(rows) else 0
            ),
        }
        if return_action_logits:
            result["action_logits"] = action_logits
            result["action_rows"] = rows
        return result

    def action_imitation_unroll(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        termination: torch.Tensor,
        covered: torch.Tensor,
        segment_starts: torch.Tensor,
        segment_lengths: torch.Tensor,
        *,
        behavior_action_weight: float = 1.0,
        termination_duration_weight: float = 0.1,
        stop_threshold: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Jointly train persistent latents and termination from RHCR actions."""
        batch, ticks = frames.shape[:2]
        flat_frames = frames.reshape(batch * ticks, *frames.shape[2:])
        policy_spatial = self.policy_backbone(flat_frames)
        decoder_spatial = self.decoder_backbone(flat_frames)
        policy_pooled = policy_spatial.mean(dim=(2, 3)).view(batch, ticks, -1)
        policy_spatial = policy_spatial.view(batch, ticks, *policy_spatial.shape[1:])
        decoder_pooled = decoder_spatial.mean(dim=(2, 3)).view(batch, ticks, -1)
        decoder_spatial = decoder_spatial.view(
            batch, ticks, *decoder_spatial.shape[1:]
        )
        h = frames.new_zeros(batch, self.tokenizer_config.hidden_dim)
        l = frames.new_zeros(batch, self.tokenizer_config.hidden_dim)
        h_states: list[torch.Tensor] = []
        l_states: list[torch.Tensor] = []
        for tick in range(ticks):
            h = self.gru_h(policy_pooled[:, tick], h)
            l = self.gru_l(decoder_pooled[:, tick], l)
            h_states.append(h)
            l_states.append(l)
        h_states_t = torch.stack(h_states, 1)
        l_states_t = torch.stack(l_states, 1)
        candidate_latents = self.issue_latent(
            h_states_t.reshape(batch * ticks, -1),
            policy_spatial.reshape(batch * ticks, *policy_spatial.shape[2:]),
        )
        candidate_latents = candidate_latents.view(batch, ticks, -1)
        termination_logits = self.policy_termination_head(h_states_t).squeeze(-1)

        active_latents = persistent_issued_latents(
            candidate_latents, termination_logits, covered, stop_threshold,
        )

        covered_rows = torch.nonzero(covered.reshape(-1)).squeeze(-1)
        logits = self.decode(
            decoder_spatial.reshape(
                batch * ticks, *decoder_spatial.shape[2:]
            ).index_select(0, covered_rows),
            active_latents.reshape(batch * ticks, -1).index_select(0, covered_rows),
            l_states_t.reshape(batch * ticks, -1).index_select(0, covered_rows),
        )
        dense_logits = logits.new_zeros(batch * ticks, NUM_ACTIONS)
        dense_logits.index_copy_(0, covered_rows, logits)
        dense_logits = dense_logits.view(batch, ticks, NUM_ACTIONS)

        segment_action_losses = []
        duration_losses = []
        duration_logits_all = []
        duration_targets_all = []
        first_matches = []
        exact_matches = []
        endpoint_matches = []
        start_pairs = torch.nonzero(segment_starts)
        if int(start_pairs.shape[0]) == 0:
            raise ValueError("action imitation requires one RHCR segment per branch")
        deltas = frames.new_tensor([
            ACTION_TO_DELTA[action] for action in range(NUM_ACTIONS)
        ])
        for pair in start_pairs:
            batch_index, start = int(pair[0]), int(pair[1])
            length = int(segment_lengths[batch_index, start])
            if length <= 0:
                raise ValueError("RHCR segment length must be positive")
            end = start + length
            segment_logits = dense_logits[batch_index, start:end]
            segment_actions = actions[batch_index, start:end]
            segment_action_losses.append(F.cross_entropy(
                segment_logits, segment_actions,
            ))
            predicted_actions = segment_logits.argmax(-1)
            first_matches.append(predicted_actions[0] == segment_actions[0])
            exact_matches.append((predicted_actions == segment_actions).all())
            predicted_endpoint = deltas.index_select(0, predicted_actions).sum(0)
            expert_endpoint = deltas.index_select(0, segment_actions).sum(0)
            endpoint_matches.append((predicted_endpoint == expert_endpoint).all())

            # Pre-action renewal convention: the issuance tick has no prior
            # token to terminate. Continue on the next length-1 action ticks,
            # then renew on the frame immediately after the segment.
            segment_termination = termination_logits[batch_index, start + 1 : end + 1]
            segment_targets = termination[batch_index, start + 1 : end + 1]
            if int(segment_termination.numel()) != length:
                raise ValueError("policy IL branch lacks its post-segment boundary frame")
            duration_losses.append(F.binary_cross_entropy_with_logits(
                segment_termination, segment_targets,
            ))
            duration_logits_all.append(segment_termination)
            duration_targets_all.append(segment_targets)

        behavior_action_loss = torch.stack(segment_action_losses).mean()
        termination_duration_loss = torch.stack(duration_losses).mean()
        total_loss = (
            float(behavior_action_weight) * behavior_action_loss
            + float(termination_duration_weight) * termination_duration_loss
        )
        action_targets = actions.reshape(-1).index_select(0, covered_rows)
        predicted_actions_all = logits.argmax(-1)
        termination_rows = torch.cat(duration_logits_all)
        termination_targets = torch.cat(duration_targets_all) > 0.5
        termination_hard = torch.sigmoid(termination_rows) >= float(stop_threshold)

        predicted_durations: list[int] = []
        for pair in start_pairs:
            batch_index, start = int(pair[0]), int(pair[1])
            length = int(segment_lengths[batch_index, start])
            end = start + length
            duration = 1  # the issuance tick's action
            for tick in range(start + 1, end + 1):
                if bool(torch.sigmoid(termination_logits[batch_index, tick]) >= float(stop_threshold)):
                    predicted_durations.append(duration)
                    duration = 0
                if tick < end:
                    duration += 1
            if duration:
                predicted_durations.append(duration)
        predicted_mean_duration = termination_logits.new_tensor(
            float(sum(predicted_durations) / max(len(predicted_durations), 1))
        )
        expert_mean_duration = segment_lengths[segment_starts].float().mean()
        return {
            "loss": total_loss,
            "behavior_action_loss": behavior_action_loss,
            "termination_duration_loss": termination_duration_loss,
            "action_accuracy": (predicted_actions_all == action_targets).float().mean(),
            "first_action_accuracy": torch.stack(first_matches).float().mean(),
            "exact_segment_accuracy": torch.stack(exact_matches).float().mean(),
            "endpoint_accuracy": torch.stack(endpoint_matches).float().mean(),
            "predicted_termination_rate": termination_hard.float().mean(),
            "expert_termination_rate": termination_targets.float().mean(),
            "predicted_mean_duration": predicted_mean_duration,
            "expert_mean_duration": expert_mean_duration,
            "early_termination_rate": (termination_hard & ~termination_targets).float().mean(),
            "late_termination_rate": (
                ((~termination_hard) & termination_targets).float().sum()
                / termination_targets.float().sum().clamp_min(1.0)
            ),
        }

    def checkpoint(self) -> dict:
        return {
            "architecture": "deterministic_spatial_online_dual", "tokenizer_config": asdict(self.tokenizer_config),
            "policy_config": asdict(self.policy_config), "state_dict": self.state_dict(),
        }


def _copy_module(module: nn.Module) -> nn.Module:
    """Deep copy preserving parameters and buffers (shares nothing)."""
    import copy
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
