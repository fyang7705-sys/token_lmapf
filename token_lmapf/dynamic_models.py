from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .constants import ACTION_TO_DELTA, NUM_ACTIONS, WAIT


@dataclass(frozen=True)
class DynamicTokenizerConfig:
    """Geometry/coordination factorised recurrent path tokenizer."""

    architecture: str = "dynamic_dual"
    geometry_codebook_size: int = 48
    coordination_codebook_size: int = 16
    geometry_embedding_dim: int = 32
    coordination_embedding_dim: int = 24
    hidden_dim: int = 256
    max_len: int = 10
    commitment_beta: float = 0.25
    reconstruction_weight: float = 1.0
    diversity_weight: float = 0.1
    token_margin_weight: float = 0.5
    token_margin: float = 0.25
    cycle_weight: float = 0.25
    geometry_weight: float = 0.25
    coordination_weight: float = 0.25
    decoder_heads: int = 4
    decoder_layers: int = 2
    decoder_feedforward_dim: int = 512
    decoder_dropout: float = 0.1

    @property
    def codebook_size(self) -> int:
        return self.geometry_codebook_size * self.coordination_codebook_size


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
        return_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Unroll [B,T,3,H,W]; burn-in initializes state without a long graph.

        With ``return_states`` also returns the per-tick states [B,T,H].
        """
        state = hidden
        states: list[torch.Tensor] = []
        for tick in range(frames.shape[1]):
            frame = frames[:, tick]
            if tick < burn_in:
                with torch.no_grad():
                    state, _ = self(frame[:, :1], frame[:, 1:2], frame[:, 2:3], state)
                state = state.detach()
            else:
                state, _ = self(frame[:, :1], frame[:, 1:2], frame[:, 2:3], state)
            states.append(state)
        if state is None:
            raise ValueError("context sequence must contain at least one frame")
        if return_states:
            return state, torch.stack(states, 1)
        return state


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
    """Dynamic conditional dual-token VQ-VAE.

    The geometry posterior is structurally blind to occupancy.  The
    coordination posterior and decoder consume the recurrent dynamic context.
    """

    def __init__(self, config: DynamicTokenizerConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.shared_context = SharedRecurrentContext(h)
        self.geometry_map = nn.Sequential(
            nn.Conv2d(2, 48, 3, padding=1), nn.ReLU(),
            nn.Conv2d(48, h, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.action_embedding = nn.Embedding(NUM_ACTIONS, 32)
        self.action_encoder = nn.GRU(32, h, batch_first=True)
        self.geometry_latent = nn.Linear(2 * h, config.geometry_embedding_dim)
        self.coordination_latent = nn.Linear(2 * h, config.coordination_embedding_dim)
        self.geometry_codebook = nn.Embedding(config.geometry_codebook_size, config.geometry_embedding_dim)
        self.coordination_codebook = nn.Embedding(config.coordination_codebook_size, config.coordination_embedding_dim)
        nn.init.uniform_(self.geometry_codebook.weight, -0.05, 0.05)
        nn.init.uniform_(self.coordination_codebook.weight, -0.05, 0.05)

        code_dim = config.geometry_embedding_dim + config.coordination_embedding_dim
        self.context_projection = nn.Linear(h + code_dim, h)
        self.memory_projection = nn.Linear(h, h)
        self.code_tokens = nn.Linear(code_dim, 2 * h)
        self.film = nn.Linear(code_dim, 2 * h)
        layer = nn.TransformerDecoderLayer(
            h, config.decoder_heads, config.decoder_feedforward_dim,
            config.decoder_dropout, batch_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, config.decoder_layers)
        self.decoder_norm = nn.LayerNorm(h)
        self.action_head = nn.Linear(h, NUM_ACTIONS)
        self.geometry_classifier = nn.Linear(config.geometry_embedding_dim, 6)
        self.coordination_classifier = nn.Linear(config.coordination_embedding_dim, 5)
        self.cycle_geometry = nn.Linear(h, config.geometry_codebook_size)
        self.cycle_coordination = nn.Linear(h, config.coordination_codebook_size)
        # Legacy tokenizer online low branch retained for old checkpoints.
        # OnlineDualToken v1 uses policy-side termination instead.
        self.low_level_gru = nn.GRUCell(h, h)
        self.low_level_gru.load_state_dict(self.shared_context.gru.state_dict())
        self.termination_head = nn.Linear(h, 1)
        nn.init.constant_(self.termination_head.bias, -1.0)

    @staticmethod
    def _nearest(latent: torch.Tensor, codebook: nn.Embedding) -> tuple[torch.Tensor, torch.Tensor]:
        distances = torch.cdist(latent, codebook.weight).square()
        codes = distances.argmin(-1)
        return codebook(codes), codes

    def split_codes(self, codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.div(codes, self.config.coordination_codebook_size, rounding_mode="floor"), (
            codes % self.config.coordination_codebook_size
        )

    def join_codes(self, geometry: torch.Tensor, coordination: torch.Tensor) -> torch.Tensor:
        return geometry * self.config.coordination_codebook_size + coordination

    def _action_features(
        self, actions: torch.Tensor | None, lengths: torch.Tensor, action_probs: torch.Tensor | None = None
    ) -> torch.Tensor:
        embedded = action_probs @ self.action_embedding.weight if action_probs is not None else self.action_embedding(actions)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.clamp(1, embedded.shape[1]).cpu(), batch_first=True, enforce_sorted=False
        )
        return self.action_encoder(packed)[1][-1]

    def encode(
        self, patch: torch.Tensor, distance: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor,
        dynamic: torch.Tensor | None = None, recurrent_hidden: torch.Tensor | None = None,
        context_sequence: torch.Tensor | None = None, burn_in: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if dynamic is None:
            dynamic = torch.zeros_like(patch)
        context = (
            self.shared_context.unroll(context_sequence, recurrent_hidden, burn_in)
            if context_sequence is not None else self.shared_context(patch, dynamic, distance, recurrent_hidden)[0]
        )
        action = self._action_features(actions, lengths)
        geometry_latent = self.geometry_latent(torch.cat((self.geometry_map(torch.cat((patch, distance), 1)), action), -1))
        coordination_latent = self.coordination_latent(torch.cat((context, action), -1))
        geometry_quantized, geometry_codes = self._nearest(geometry_latent, self.geometry_codebook)
        coordination_quantized, coordination_codes = self._nearest(coordination_latent, self.coordination_codebook)
        return geometry_latent, geometry_quantized, geometry_codes, coordination_latent, coordination_quantized, coordination_codes, context

    def decode_step(
        self, patch: torch.Tensor, distance: torch.Tensor, geometry: torch.Tensor,
        coordination: torch.Tensor, dynamic: torch.Tensor | None = None,
        recurrent_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One-step decode: query = current GRU state + code, memory = code tokens + spatial.

        There is no position embedding: step identity must come from the
        current frame and the recurrent state, which is exactly the
        training/online alignment (per-tick real observation + per-tick state).
        """
        if dynamic is None:
            dynamic = torch.zeros_like(patch)
        if recurrent_context is None:
            recurrent_context, spatial = self.shared_context(patch, dynamic, distance)
        else:
            spatial = self.shared_context.backbone(torch.cat((patch, dynamic, distance), 1))
        code = torch.cat((geometry, coordination), -1)
        memory = self.memory_projection(spatial.flatten(2).transpose(1, 2))
        code_memory = self.code_tokens(code).view(code.shape[0], 2, -1)
        memory = torch.cat((code_memory, memory), 1)
        query = torch.tanh(self.context_projection(torch.cat((recurrent_context, code), -1)))[:, None]
        gamma, beta = self.film(code).chunk(2, -1)
        query = query * (1 + gamma[:, None]) + beta[:, None]
        decoded = self.decoder_norm(self.decoder(query, memory))
        return self.action_head(decoded[:, 0])

    def decode_step_online(
        self, patch: torch.Tensor, dynamic: torch.Tensor, distance: torch.Tensor,
        geometry: torch.Tensor, coordination: torch.Tensor, low_state: torch.Tensor,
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
        code = torch.cat((geometry, coordination), -1)
        memory = self.memory_projection(spatial.flatten(2).transpose(1, 2))
        code_memory = self.code_tokens(code).view(code.shape[0], 2, -1)
        memory = torch.cat((code_memory, memory), 1)
        query = torch.tanh(self.context_projection(torch.cat((low_state, code), -1)))[:, None]
        gamma, beta = self.film(code).chunk(2, -1)
        query = query * (1 + gamma[:, None]) + beta[:, None]
        decoded = self.decoder_norm(self.decoder(query, memory))
        feature = decoded[:, 0]
        return self.action_head(feature), self.termination_head(feature).squeeze(-1), low_state

    def decode_steps(
        self, frames: torch.Tensor, states: torch.Tensor,
        geometry: torch.Tensor, coordination: torch.Tensor,
    ) -> torch.Tensor:
        """Decode D independent steps in one forward: [B,D,3,H,W] + [B,D,H] -> [B,D,NUM_ACTIONS].

        Each step is an independent single-query decode conditioned on that
        step's frame and GRU state; steps do not autoregress on each other.
        """
        batch, steps = frames.shape[:2]
        flat_frames = frames.reshape(batch * steps, *frames.shape[2:])
        flat_states = states.reshape(batch * steps, states.shape[-1])
        flat_geometry = geometry.unsqueeze(1).expand(batch, steps, -1).reshape(batch * steps, -1)
        flat_coordination = coordination.unsqueeze(1).expand(batch, steps, -1).reshape(batch * steps, -1)
        logits = self.decode_step(
            flat_frames[:, 0:1], flat_frames[:, 2:3], flat_geometry, flat_coordination,
            flat_frames[:, 1:2], flat_states,
        )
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
        goal_delta = torch.zeros((patch.shape[0], 2), device=patch.device) if goal_delta is None else goal_delta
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
        _, states = self.shared_context.unroll(sequence, recurrent_hidden, burn_in, return_states=True)
        offset = 0 if context_sequence is None else context_sequence.shape[1] - 1
        context = states[:, offset]
        # Encode without re-unrolling the history: one step from the prior state.
        prior = states[:, offset - 1] if offset > 0 else None
        gl, gq, gc, cl, cq, cc, _ = self.encode(patch, distance, actions, lengths, dynamic, prior, None, 0)
        gst = gl + (gq - gl).detach() if quantize else gl
        cst = cl + (cq - cl).detach() if quantize else cl
        decode_states = states[:, offset : offset + decode_frames.shape[1]]
        logits = self.decode_steps(decode_frames, decode_states, gst, cst)
        reconstruction, targets = self._reconstruction(logits, actions, lengths)

        # Swap one factor while keeping state fixed. Correct tokens must beat
        # both counterfactual reconstructions by a configurable margin. If the
        # decoder ignored the code, base == negative and the margin loss stays
        # positive, so this directly anchors the code-action binding.
        fallback = torch.roll(torch.arange(patch.shape[0], device=patch.device), 1)
        coordination_target = coordination_labels(actions, lengths, goal_delta)
        geometry_target = semantics if semantics is not None else torch.zeros_like(gc)
        # Hard negatives isolate one factor: geometry swaps retain the same
        # coordination mode; coordination swaps retain the same geometry class.
        not_self = ~torch.eye(patch.shape[0], dtype=torch.bool, device=patch.device)
        geo_candidates = (coordination_target[:, None] == coordination_target[None]) & (
            geometry_target[:, None] != geometry_target[None]
        ) & not_self
        coord_candidates = (geometry_target[:, None] == geometry_target[None]) & (
            coordination_target[:, None] != coordination_target[None]
        ) & not_self
        geo_has, geo_index = geo_candidates.any(1), geo_candidates.float().argmax(1)
        coord_has, coord_index = coord_candidates.any(1), coord_candidates.float().argmax(1)
        geo_index = torch.where(geo_has, geo_index, fallback)
        coord_index = torch.where(coord_has, coord_index, fallback)
        geo_logits = self.decode_steps(decode_frames, decode_states, gst[geo_index], cst)
        coord_logits = self.decode_steps(decode_frames, decode_states, gst, cst[coord_index])
        geo_negative = self._reconstruction(geo_logits, actions, lengths)[0]
        coord_negative = self._reconstruction(coord_logits, actions, lengths)[0]
        margin_loss = F.relu(self.config.token_margin + reconstruction - geo_negative) + F.relu(
            self.config.token_margin + reconstruction - coord_negative
        )

        # Differentiable decode -> re-encode cycle. The cycle heads recover
        # the exact two hard token identities from soft action distributions.
        probs = logits.softmax(-1)
        action_features = self._action_features(None, lengths, probs)
        # Keep only a weak state shortcut: token identity must primarily be
        # recoverable from the decoded soft action sequence.
        cycle_state = torch.tanh(action_features + 0.1 * context)
        cycle_geometry_logits = self.cycle_geometry(cycle_state)
        cycle_coordination_logits = self.cycle_coordination(cycle_state)
        cycle_geo = F.cross_entropy(cycle_geometry_logits, gc)
        cycle_coord = F.cross_entropy(cycle_coordination_logits, cc)
        cycle_loss = cycle_geo + cycle_coord

        geometry_loss = F.cross_entropy(self.geometry_classifier(gst), geometry_target)
        coordination_loss = F.cross_entropy(self.coordination_classifier(cst), coordination_target)
        codebook_loss = F.mse_loss(gq, gl.detach()) + F.mse_loss(cq, cl.detach())
        commitment = F.mse_loss(gl, gq.detach()) + F.mse_loss(cl, cq.detach())
        gp = torch.softmax(-torch.cdist(gl, self.geometry_codebook.weight).square(), -1).mean(0)
        cp = torch.softmax(-torch.cdist(cl, self.coordination_codebook.weight).square(), -1).mean(0)
        diversity = (gp * (gp.clamp_min(1e-8).log() + torch.log(gp.new_tensor(float(len(gp)))))).sum()
        diversity += (cp * (cp.clamp_min(1e-8).log() + torch.log(cp.new_tensor(float(len(cp)))))).sum()
        loss = (
            self.config.reconstruction_weight * reconstruction + codebook_loss
            + self.config.commitment_beta * commitment
            + self.config.diversity_weight * diversity + self.config.token_margin_weight * margin_loss
            + self.config.cycle_weight * cycle_loss + self.config.geometry_weight * geometry_loss
            + self.config.coordination_weight * coordination_loss
        )
        codes = self.join_codes(gc, cc)
        zero = loss.new_zeros(())
        return {
            "loss": loss, "reconstruction_loss": reconstruction,
            "codebook_loss": codebook_loss, "commitment_loss": commitment, "diversity_loss": diversity,
            "token_margin_loss": margin_loss, "cycle_loss": cycle_loss, "geometry_loss": geometry_loss,
            "coordination_loss": coordination_loss, "geometry_cycle_loss": cycle_geo,
            "coordination_cycle_loss": cycle_coord, "true_vs_swap_gap": ((geo_negative + coord_negative) / 2 - reconstruction),
            "geometry_cycle_logits": cycle_geometry_logits, "coordination_cycle_logits": cycle_coordination_logits,
            "geometry_swap_logits": geo_logits,
            "coordination_swap_logits": coord_logits,
            "logits": logits, "targets": targets,
            "codes": codes, "geometry_codes": gc,
            "coordination_codes": cc, "semantic_logits": self.geometry_classifier(gst), "latent": torch.cat((gl, cl), -1),
            "static_safety_loss": zero, "rollout_static_safety_loss": zero, "unsafe_action_margin_loss": zero,
        }

    def checkpoint(self) -> dict:
        return {"architecture": self.config.architecture, "config": asdict(self.config), "state_dict": self.state_dict()}


@dataclass(frozen=True)
class DynamicPolicyConfig:
    architecture: str = "dynamic_dual"
    geometry_codebook_size: int = 48
    coordination_codebook_size: int = 16
    hidden_dim: int = 256
    dropout: float = 0.1

    @property
    def codebook_size(self) -> int:
        return self.geometry_codebook_size * self.coordination_codebook_size


class RecurrentDualTokenPolicy(nn.Module):
    def __init__(self, config: DynamicPolicyConfig):
        super().__init__()
        self.config = config
        self.shared_context = SharedRecurrentContext(config.hidden_dim)
        self.geometry_head = nn.Sequential(nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.geometry_codebook_size))
        self.geometry_embedding = nn.Embedding(config.geometry_codebook_size, config.hidden_dim)
        self.coordination_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.hidden_dim), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, config.coordination_codebook_size),
        )
        # The stop head decides when the running token naturally ends
        # (label = decision-frame flag), replacing the legacy interrupt head.
        self.stop_head = nn.Linear(config.hidden_dim, 1)
        nn.init.constant_(self.stop_head.bias, -2.0)

    def forward(self, patch, goal_delta, dynamic, distance, hidden=None, return_state=False, context_sequence=None, burn_in=0, **_):
        del goal_delta  # goal information arrives through the patch/distance channels
        state = (
            self.shared_context.unroll(context_sequence, hidden, burn_in)
            if context_sequence is not None else self.shared_context(patch, dynamic, distance, hidden)[0]
        )
        geo = self.geometry_head(state)
        coord = self.coordination_head(state[:, None] + self.geometry_embedding.weight[None])
        joint = F.log_softmax(geo, -1)[:, :, None] + F.log_softmax(coord, -1)
        joint = joint.flatten(1)
        if return_state:
            return joint, state, self.stop_head(state).squeeze(-1)
        return joint

    def checkpoint(self) -> dict:
        return {"architecture": self.config.architecture, "config": asdict(self.config), "state_dict": self.state_dict()}


def policy_from_tokenizer(tokenizer: DynamicDualVQVAE, dropout: float = 0.1) -> RecurrentDualTokenPolicy:
    config = DynamicPolicyConfig(
        geometry_codebook_size=tokenizer.config.geometry_codebook_size,
        coordination_codebook_size=tokenizer.config.coordination_codebook_size,
        hidden_dim=tokenizer.config.hidden_dim,
        dropout=dropout,
    )
    policy = RecurrentDualTokenPolicy(config)
    policy.shared_context.load_state_dict(tokenizer.shared_context.state_dict())
    return policy


class OnlineDualToken(nn.Module):
    """docs/onlineML.md online-learning system: one shared CNN, two GRUs.

    ``GRU_H`` (copied from the SFT policy) selects codes and predicts token
    termination; ``GRU_L`` (fresh, initialized from the shared GRU weights)
    feeds the decoder, which outputs tick-level action logits only. Both GRUs
    run the whole episode and reset only at episode start; the CNN and
    codebooks stay frozen during online
    learning. The decoder stack (transformer, heads, code FiLM) is copied
    from the tokenizer, whose own encoder/codebooks remain the frozen
    oracle-label machinery.
    """

    def __init__(self, tokenizer: DynamicDualVQVAE, policy: RecurrentDualTokenPolicy):
        super().__init__()
        self.tokenizer_config = tokenizer.config
        self.policy_config = policy.config
        h = tokenizer.config.hidden_dim
        # Shared CNN: one backbone serves both GRUs (pooled) and the decoder
        # (spatial features).
        self.backbone = _copy_module(tokenizer.shared_context.backbone)
        # High branch: GRU_H + code heads from the SFT policy.
        self.gru_h = _copy_module(policy.shared_context.gru)
        self.geometry_head = _copy_module(policy.geometry_head)
        self.geometry_embedding = _copy_module(policy.geometry_embedding)
        self.coordination_head = _copy_module(policy.coordination_head)
        # Low branch: GRU_L initialized from the shared GRU weights.
        self.gru_l = nn.GRUCell(h, h)
        self.gru_l.load_state_dict(tokenizer.shared_context.gru.state_dict())
        # Decoder stack copied from the tokenizer.
        self.context_projection = _copy_module(tokenizer.context_projection)
        self.memory_projection = _copy_module(tokenizer.memory_projection)
        self.code_tokens = _copy_module(tokenizer.code_tokens)
        self.film = _copy_module(tokenizer.film)
        self.decoder = _copy_module(tokenizer.decoder)
        self.decoder_norm = _copy_module(tokenizer.decoder_norm)
        self.action_head = _copy_module(tokenizer.action_head)
        # Frozen codebooks (code -> embedding for decode conditioning).
        self.geometry_codebook = _copy_module(tokenizer.geometry_codebook)
        self.coordination_codebook = _copy_module(tokenizer.coordination_codebook)
        self.policy_termination_head = nn.Linear(h, 1)
        nn.init.constant_(self.policy_termination_head.bias, -1.0)

    # -- execution ---------------------------------------------------------

    def advance(
        self, patch: torch.Tensor, dynamic: torch.Tensor, distance: torch.Tensor,
        h: torch.Tensor | None = None, l: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance both GRUs one tick; return (joint_logits, termination_logit, h, l, spatial).

        ``spatial`` is the backbone feature map of this tick's frame, cached
        so the decoder can reuse it without a second CNN forward.
        """
        spatial = self.backbone(torch.cat((patch, dynamic, distance), 1))
        pooled = spatial.mean(dim=(2, 3))
        if h is None:
            h = torch.zeros_like(pooled)
        if l is None:
            l = torch.zeros_like(pooled)
        h = self.gru_h(pooled, h)
        l = self.gru_l(pooled, l)
        geo = self.geometry_head(h)
        coord = self.coordination_head(h[:, None] + self.geometry_embedding.weight[None])
        joint = F.log_softmax(geo, -1)[:, :, None] + F.log_softmax(coord, -1)
        termination_logit = self.policy_termination_head(h).squeeze(-1)
        return joint.flatten(1), termination_logit, h, l, spatial

    def decode(
        self, spatial: torch.Tensor, geometry: torch.Tensor, coordination: torch.Tensor,
        low_state: torch.Tensor,
    ) -> torch.Tensor:
        """One decoder step under the already-advanced low state.

        Returns tick-level action logits. Token termination is predicted from
        the policy-side GRU_H state by ``policy_termination_head``.
        """
        code = torch.cat((geometry, coordination), -1)
        memory = self.memory_projection(spatial.flatten(2).transpose(1, 2))
        code_memory = self.code_tokens(code).view(code.shape[0], 2, -1)
        memory = torch.cat((code_memory, memory), 1)
        query = torch.tanh(self.context_projection(torch.cat((low_state, code), -1)))[:, None]
        gamma, beta = self.film(code).chunk(2, -1)
        query = query * (1 + gamma[:, None]) + beta[:, None]
        feature = self.decoder_norm(self.decoder(query, memory))[:, 0]
        return self.action_head(feature)

    # -- training ----------------------------------------------------------

    def unroll(
        self, frames: torch.Tensor, codes: torch.Tensor, actions: torch.Tensor,
        termination: torch.Tensor, covered: torch.Tensor, segment_starts: torch.Tensor,
        init_h: torch.Tensor | None = None, init_l: torch.Tensor | None = None,
        burn_in: int = 0, action_loss_weight: float = 1.0, termination_weight: float = 1.0,
        decode_codes: str = "labels",
        kl_policy: torch.nn.Module | None = None, kl_weight: float = 0.0,
        return_action_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Full-sequence unroll for SFT/online imitation.

        ``frames`` [B,T,3,H,W]; ``codes`` [B,T] teacher-forced segment codes;
        ``actions`` [B,T] expert actions; ``termination`` [B,T] float labels
        (1 at the last action of each segment); ``covered`` [B,T] bool ticks
        inside expert segments; ``segment_starts`` [B,T] bool ticks where a
        segment begins (code CE is supervised there). Both GRUs advance over
        the whole sequence; the decoder decodes every covered tick
        (independent single-query steps, one transformer forward over the
        covered flat batch).

        ``decode_codes="labels"`` feeds the decoder the
        teacher-forced label codes; ``decode_codes="policy"`` feeds each
        covered tick the policy's own argmax code (detached), matching the
        inference-time decoder input exactly. The online low phase uses
        "policy": at execution the head sees the policy's self-generated
        codes (25% label agreement after online fine-tuning), so training it
        on label codes teaches the wrong termination semantics and it
        over-fires in the field (r6: sigmoid 0.17 -> 0.48-0.61 on drifted
        codes, token length 4.69 -> 1.61). The high-level loss always uses
        the label codes (``codes``), so high-level learning is unaffected.
        """
        batch, ticks = frames.shape[:2]
        flat_frames = frames.reshape(batch * ticks, *frames.shape[2:])
        spatial = self.backbone(flat_frames)
        pooled = spatial.mean(dim=(2, 3)).view(batch, ticks, -1)
        spatial = spatial.view(batch, ticks, *spatial.shape[1:])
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
                    h = self.gru_h(pooled[:, tick], h.detach())
                    l = self.gru_l(pooled[:, tick], l.detach())
                h = h.detach(); l = l.detach()
            else:
                h = self.gru_h(pooled[:, tick], h)
                l = self.gru_l(pooled[:, tick], l)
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
            decode_source = codes.reshape(-1)
            if decode_codes == "policy":
                # The decoder sees exactly what inference
                # feeds it: the policy's own argmax code at every covered
                # tick (detached, so the high level is not trained through
                # the decode path).
                state = h_states.reshape(batch * ticks, -1)
                with torch.no_grad():
                    geo = self.geometry_head(state)
                    coord = self.coordination_head(
                        state[:, None] + self.geometry_embedding.weight[None]
                    )
                    joint = (F.log_softmax(geo, -1)[:, :, None] + F.log_softmax(coord, -1)).flatten(1)
                    decode_source = joint.argmax(-1)
            gc, cc = self.split_codes(decode_source[rows])
            action_logits = self.decode(
                spatial.reshape(batch * ticks, *spatial.shape[2:]).index_select(0, rows),
                self.geometry_codebook(gc), self.coordination_codebook(cc),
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
            geo = self.geometry_head(state)
            coord = self.coordination_head(state[:, None] + self.geometry_embedding.weight[None])
            joint = (F.log_softmax(geo, -1)[:, :, None] + F.log_softmax(coord, -1)).flatten(1)
            targets = codes.reshape(-1)[start_rows]
            high_loss = F.nll_loss(joint, targets)
            high_accuracy = (joint.argmax(-1) == targets).float().mean()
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

    def split_codes(self, codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.div(codes, self.tokenizer_config.coordination_codebook_size, rounding_mode="floor"), (
            codes % self.tokenizer_config.coordination_codebook_size
        )

    def join_codes(self, geometry: torch.Tensor, coordination: torch.Tensor) -> torch.Tensor:
        return geometry * self.tokenizer_config.coordination_codebook_size + coordination

    def checkpoint(self) -> dict:
        return {
            "architecture": "online_dual", "tokenizer_config": asdict(self.tokenizer_config),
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

    The tokenizer (encoder + codebooks + its own decoder machinery) is
    rebuilt from the embedded config so oracle encoding can reuse it.
    Checkpoints written after the twin-weight fix carry the twin's own
    state_dict ("twin_state_dict"); older checkpoints fall back to a
    tokenizer_event.pt beside the checkpoint (the SFT source-run tokenizer
    the twin was copied from). Without either, the twin stays randomly
    initialized — the branch codes it produces are garbage, so the caller
    gets an explicit warning instead of silent garbage.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "online_dual":
        raise ValueError("expected an online_dual checkpoint")
    if not any(key.startswith("policy_termination_head.") for key in checkpoint["state_dict"]):
        raise ValueError("online_dual checkpoint predates policy-side termination; rerun SFT")
    tokenizer = DynamicDualVQVAE(DynamicTokenizerConfig(**checkpoint["tokenizer_config"]))
    policy = RecurrentDualTokenPolicy(DynamicPolicyConfig(**checkpoint["policy_config"]))
    system = OnlineDualToken(tokenizer, policy)
    system.load_state_dict(checkpoint["state_dict"])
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
    if weights is not None:
        source = "checkpoint"
    else:
        import os
        external = os.path.join(os.path.dirname(str(path)), "tokenizer_event.pt")
        if not os.path.exists(external):
            print(
                f"WARNING: no twin_state_dict in {path} and no tokenizer_event.pt "
                f"beside it — the twin stays randomly initialized (garbage codes)"
            )
            return
        external_checkpoint = torch.load(external, map_location=device, weights_only=True)
        if external_checkpoint.get("architecture") != "dynamic_dual":
            raise ValueError(f"expected a dynamic_dual tokenizer: {external}")
        weights = external_checkpoint["state_dict"]
        source = external
    missing, unexpected = tokenizer.load_state_dict(weights, strict=False)
    if any("low_level_gru" in name for name in missing):
        # Same backfill as load_dynamic_tokenizer: pre-online-learning
        # tokenizers predate the low GRU; copy the shared GRU weights.
        tokenizer.low_level_gru.load_state_dict(tokenizer.shared_context.gru.state_dict())
    if source != "checkpoint":
        print(f"twin weights restored from {source}")


def load_dynamic_tokenizer(path: str, device: torch.device | str = "cpu") -> DynamicDualVQVAE:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "dynamic_dual":
        raise ValueError("expected a dynamic_dual tokenizer checkpoint")
    model = DynamicDualVQVAE(DynamicTokenizerConfig(**checkpoint["config"]))
    # Pre-online-learning checkpoints predate the low-level GRU and legacy
    # tokenizer termination head; initialize those from the shared GRU and a
    # fresh head respectively.
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    if any("low_level_gru" in name for name in missing):
        # Constructor copied the then-random shared GRU; re-copy after the
        # checkpoint overwrote it. The termination head keeps its fresh init
        # (bias -1.0), which SFT then tunes.
        model.low_level_gru.load_state_dict(model.shared_context.gru.state_dict())
    return model.to(device).eval()


def load_dynamic_policy(path: str, device: torch.device | str = "cpu") -> RecurrentDualTokenPolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "dynamic_dual":
        raise ValueError("expected a dynamic_dual policy checkpoint")
    model = RecurrentDualTokenPolicy(DynamicPolicyConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
