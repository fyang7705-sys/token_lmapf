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
    length_weight: float = 0.5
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
        self, frames: torch.Tensor, hidden: torch.Tensor | None = None, burn_in: int = 0
    ) -> torch.Tensor:
        """Unroll [B,T,3,H,W]; burn-in initializes state without a long graph."""
        state = hidden
        for tick in range(frames.shape[1]):
            frame = frames[:, tick]
            if tick < burn_in:
                with torch.no_grad():
                    state, _ = self(frame[:, :1], frame[:, 1:2], frame[:, 2:3], state)
                state = state.detach()
            else:
                state, _ = self(frame[:, :1], frame[:, 1:2], frame[:, 2:3], state)
        if state is None:
            raise ValueError("context sequence must contain at least one frame")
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
        self.position_embedding = nn.Embedding(config.max_len + 1, h)
        layer = nn.TransformerDecoderLayer(
            h, config.decoder_heads, config.decoder_feedforward_dim,
            config.decoder_dropout, batch_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, config.decoder_layers)
        self.decoder_norm = nn.LayerNorm(h)
        self.action_head = nn.Linear(h, NUM_ACTIONS)
        self.length_head = nn.Linear(h, config.max_len)
        self.geometry_classifier = nn.Linear(config.geometry_embedding_dim, 6)
        self.coordination_classifier = nn.Linear(config.coordination_embedding_dim, 5)
        self.cycle_geometry = nn.Linear(h, config.geometry_codebook_size)
        self.cycle_coordination = nn.Linear(h, config.coordination_codebook_size)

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
            embedded, lengths.clamp(1, self.config.max_len).cpu(), batch_first=True, enforce_sorted=False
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

    def _decode(
        self, patch: torch.Tensor, dynamic: torch.Tensor, distance: torch.Tensor,
        geometry: torch.Tensor, coordination: torch.Tensor, recurrent_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if recurrent_context is None:
            recurrent_context, spatial = self.shared_context(patch, dynamic, distance)
        else:
            # Decoder conditions on the same hidden vector produced by PolicyNet.
            spatial = self.shared_context.backbone(torch.cat((patch, dynamic, distance), 1))
        code = torch.cat((geometry, coordination), -1)
        memory = self.memory_projection(spatial.flatten(2).transpose(1, 2))
        code_memory = self.code_tokens(code).view(code.shape[0], 2, -1)
        memory = torch.cat((code_memory, memory), 1)
        context = torch.tanh(self.context_projection(torch.cat((recurrent_context, code), -1)))
        queries = context[:, None] + self.position_embedding(
            torch.arange(self.config.max_len + 1, device=patch.device)
        )[None]
        gamma, beta = self.film(code).chunk(2, -1)
        queries = queries * (1 + gamma[:, None]) + beta[:, None]
        decoded = self.decoder_norm(self.decoder(queries, memory))
        return self.action_head(decoded[:, 1:]), self.length_head(decoded[:, 0]), recurrent_context

    def decode_outputs(
        self, patch: torch.Tensor, distance: torch.Tensor, geometry: torch.Tensor, coordination: torch.Tensor,
        dynamic: torch.Tensor | None = None, recurrent_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dynamic is None:
            dynamic = torch.zeros_like(patch)
        return self._decode(patch, dynamic, distance, geometry, coordination, recurrent_context)[:2]

    def _reconstruction(self, logits: torch.Tensor, lengths_logits: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor):
        mask = torch.arange(self.config.max_len, device=actions.device)[None] < lengths[:, None]
        targets = actions.masked_fill(~mask, -100)
        length_targets = lengths.clamp(1, self.config.max_len) - 1
        action_loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        length_loss = F.cross_entropy(lengths_logits, length_targets)
        return action_loss + self.config.length_weight * length_loss, action_loss, length_loss, targets, length_targets

    def forward(
        self, patch: torch.Tensor, distance: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor,
        semantics: torch.Tensor | None = None, *, dynamic: torch.Tensor | None = None,
        goal_delta: torch.Tensor | None = None, quantize: bool = True, compute_safety: bool = False,
        recurrent_hidden: torch.Tensor | None = None,
        context_sequence: torch.Tensor | None = None, burn_in: int = 0,
    ) -> dict[str, torch.Tensor]:
        del compute_safety
        dynamic = torch.zeros_like(patch) if dynamic is None else dynamic
        goal_delta = torch.zeros((patch.shape[0], 2), device=patch.device) if goal_delta is None else goal_delta
        gl, gq, gc, cl, cq, cc, context = self.encode(
            patch, distance, actions, lengths, dynamic, recurrent_hidden, context_sequence, burn_in
        )
        gst = gl + (gq - gl).detach() if quantize else gl
        cst = cl + (cq - cl).detach() if quantize else cl
        logits, length_logits = self.decode_outputs(patch, distance, gst, cst, dynamic, context)
        base, reconstruction, length_loss, targets, length_targets = self._reconstruction(
            logits, length_logits, actions, lengths
        )

        # Swap one factor while keeping state fixed. Correct tokens must beat
        # both counterfactual reconstructions by a configurable margin.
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
        geo_logits, geo_lengths = self.decode_outputs(patch, distance, gst[geo_index], cst, dynamic, context)
        coord_logits, coord_lengths = self.decode_outputs(patch, distance, gst, cst[coord_index], dynamic, context)
        geo_negative = self._reconstruction(geo_logits, geo_lengths, actions, lengths)[0]
        coord_negative = self._reconstruction(coord_logits, coord_lengths, actions, lengths)[0]
        margin_loss = F.relu(self.config.token_margin + base - geo_negative) + F.relu(
            self.config.token_margin + base - coord_negative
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
            self.config.reconstruction_weight * reconstruction + self.config.length_weight * length_loss
            + codebook_loss + self.config.commitment_beta * commitment
            + self.config.diversity_weight * diversity + self.config.token_margin_weight * margin_loss
            + self.config.cycle_weight * cycle_loss + self.config.geometry_weight * geometry_loss
            + self.config.coordination_weight * coordination_loss
        )
        codes = self.join_codes(gc, cc)
        zero = loss.new_zeros(())
        return {
            "loss": loss, "reconstruction_loss": reconstruction, "length_loss": length_loss,
            "codebook_loss": codebook_loss, "commitment_loss": commitment, "diversity_loss": diversity,
            "token_margin_loss": margin_loss, "cycle_loss": cycle_loss, "geometry_loss": geometry_loss,
            "coordination_loss": coordination_loss, "geometry_cycle_loss": cycle_geo,
            "coordination_cycle_loss": cycle_coord, "true_vs_swap_gap": ((geo_negative + coord_negative) / 2 - base),
            "geometry_cycle_logits": cycle_geometry_logits, "coordination_cycle_logits": cycle_coordination_logits,
            "geometry_swap_logits": geo_logits, "coordination_swap_logits": coord_logits,
            "logits": logits, "length_logits": length_logits, "targets": targets,
            "length_targets": length_targets, "codes": codes, "geometry_codes": gc,
            "coordination_codes": cc, "semantic_logits": self.geometry_classifier(gst), "latent": torch.cat((gl, cl), -1),
            "static_safety_loss": zero, "rollout_static_safety_loss": zero, "unsafe_action_margin_loss": zero,
        }

    @torch.no_grad()
    def encode_codes(self, patch, distance, actions, lengths, dynamic=None, recurrent_hidden=None):
        encoded = self.encode(patch, distance, actions, lengths, dynamic, recurrent_hidden)
        return self.join_codes(encoded[2], encoded[5])

    @torch.no_grad()
    def decode_codes(
        self, patch: torch.Tensor, distance: torch.Tensor, codes: torch.Tensor, static_safe: bool = False,
        dynamic: torch.Tensor | None = None, recurrent_context: torch.Tensor | None = None,
    ) -> list[list[int]]:
        gc, cc = self.split_codes(codes)
        logits, length_logits = self.decode_outputs(
            patch, distance, self.geometry_codebook(gc), self.coordination_codebook(cc), dynamic, recurrent_context
        )
        lengths = length_logits.argmax(-1) + 1
        selected = logits.argmax(-1)
        if static_safe:
            rows, cols = patch.shape[-2:]
            positions = torch.tensor((rows // 2, cols // 2), device=patch.device).expand(len(codes), -1).clone()
            deltas = torch.tensor([ACTION_TO_DELTA[i] for i in range(NUM_ACTIONS)], device=patch.device)
            batch = torch.arange(len(codes), device=patch.device)[:, None]
            for step in range(self.config.max_len):
                destinations = positions[:, None] + deltas[None]
                inside = (destinations[..., 0] >= 0) & (destinations[..., 0] < rows) & (destinations[..., 1] >= 0) & (destinations[..., 1] < cols)
                x, y = destinations[..., 0].clamp(0, rows - 1), destinations[..., 1].clamp(0, cols - 1)
                safe = ~inside | (patch[:, 0][batch, x, y] <= .5)
                safe[:, WAIT] = True
                selected[:, step] = logits[:, step].masked_fill(~safe, -torch.inf).argmax(-1)
                positions = torch.where((step < lengths)[:, None], positions + deltas[selected[:, step]], positions)
        return [selected[i, :int(length)].tolist() for i, length in enumerate(lengths)]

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
        self.goal = nn.Sequential(nn.Linear(2, config.hidden_dim), nn.ReLU(), nn.Linear(config.hidden_dim, config.hidden_dim))
        self.geometry_head = nn.Sequential(nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.geometry_codebook_size))
        self.geometry_embedding = nn.Embedding(config.geometry_codebook_size, config.hidden_dim)
        self.coordination_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, config.hidden_dim), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, config.coordination_codebook_size),
        )
        self.interrupt_head = nn.Linear(config.hidden_dim, 1)
        nn.init.constant_(self.interrupt_head.bias, -2.0)

    def forward(self, patch, goal_delta, dynamic, distance, hidden=None, return_state=False, context_sequence=None, burn_in=0, **_):
        state = (
            self.shared_context.unroll(context_sequence, hidden, burn_in)
            if context_sequence is not None else self.shared_context(patch, dynamic, distance, hidden)[0]
        )
        state = state + self.goal(goal_delta)
        geo = self.geometry_head(state)
        coord = self.coordination_head(state[:, None] + self.geometry_embedding.weight[None])
        joint = F.log_softmax(geo, -1)[:, :, None] + F.log_softmax(coord, -1)
        joint = joint.flatten(1)
        if return_state:
            return joint, state, self.interrupt_head(state).squeeze(-1)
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


def load_dynamic_tokenizer(path: str, device: torch.device | str = "cpu") -> DynamicDualVQVAE:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "dynamic_dual":
        raise ValueError("expected a dynamic_dual tokenizer checkpoint")
    model = DynamicDualVQVAE(DynamicTokenizerConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def load_dynamic_policy(path: str, device: torch.device | str = "cpu") -> RecurrentDualTokenPolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != "dynamic_dual":
        raise ValueError("expected a dynamic_dual policy checkpoint")
    model = RecurrentDualTokenPolicy(DynamicPolicyConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
