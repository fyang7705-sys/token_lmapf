from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..core.constants import ACTION_TO_DELTA, NUM_ACTIONS


@dataclass(frozen=True)
class TokenizerConfig:
    codebook_size: int = 32
    embedding_dim: int = 48
    hidden_dim: int = 96
    max_len: int = 8
    commitment_beta: float = 0.25
    reconstruction_weight: float = 1.0
    diversity_weight: float = 0.1
    semantic_classes: int = 6
    semantic_weight: float = 0.2
    # Decoder predicts every action position in one forward pass.  Sequence
    # extent comes only from ``length_head``; do not add EOS/continue heads.
    decoder_type: str = "parallel_transformer_length"
    length_weight: float = 0.5
    decoder_heads: int = 4
    decoder_layers: int = 2
    decoder_feedforward_dim: int = 384
    decoder_dropout: float = 0.1
    code_semantic_weight: float = 0.0
    code_semantic_temperature: float = 0.25
    code_length_weight: float = 0.0


class MapEncoder(nn.Module):
    def __init__(self, output_dim: int, channels: int = 1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(channels, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(48 * 4, output_dim),
            nn.ReLU(),
        )

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        return self.network(patch)

    def forward_with_spatial(self, patch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the global embedding and its 4x4 decoder feature map.

        On the 11x11 local patches used here, the stride-three convolution
        produces a 4x4 feature map for decoder cross-attention.
        """
        spatial = patch
        for layer in self.network[:4]:
            spatial = layer(spatial)
        global_features = spatial
        for layer in self.network[4:]:
            global_features = layer(global_features)
        return global_features, spatial


class ConditionalVQVAE(nn.Module):
    def __init__(self, config: TokenizerConfig):
        super().__init__()
        self.config = config
        h, d = config.hidden_dim, config.embedding_dim
        self.map_encoder = MapEncoder(h, channels=2)
        self.action_embedding = nn.Embedding(5, 24)
        self.action_encoder = nn.GRU(24, h, batch_first=True)
        self.to_latent = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, d))
        self.codebook = nn.Embedding(config.codebook_size, d)
        nn.init.uniform_(self.codebook.weight, -1.0 / config.codebook_size, 1.0 / config.codebook_size)
        self.code_semantic_logits = nn.Parameter(torch.zeros(config.codebook_size, config.semantic_classes))
        self.code_length_logits = nn.Parameter(torch.zeros(config.codebook_size, config.max_len))
        self.decoder_context = nn.Sequential(nn.Linear(d + h, h), nn.Tanh())
        # Keep the existing map encoder untouched.  The decoder consumes its
        # global output together with a code embedding as one conditioning
        # token, then lets all eight action-position queries communicate in
        # two non-causal self-attention layers.
        self.position_embedding = nn.Embedding(config.max_len, h)
        self.decoder_norm = nn.LayerNorm(h)
        # Cross-attention uses the MapEncoder's compact 4x4 map-memory grid.
        self.decoder_memory_projection = nn.Linear(32, h)
        self.decoder_memory_row = nn.Embedding(4, h)
        self.decoder_memory_col = nn.Embedding(4, h)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=h,
            nhead=config.decoder_heads,
            dim_feedforward=config.decoder_feedforward_dim,
            dropout=config.decoder_dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder_transformer = nn.TransformerDecoder(decoder_layer, num_layers=config.decoder_layers)
        self.output = nn.Linear(h, NUM_ACTIONS)
        self.length_head = nn.Linear(h, config.max_len)
        if config.decoder_type != "parallel_transformer_length":
            raise ValueError(f"unsupported decoder_type={config.decoder_type}")
        if h % config.decoder_heads:
            raise ValueError("tokenizer decoder hidden_dim must be divisible by decoder_heads")
        self.semantic_head = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, config.semantic_classes))
        self.register_buffer("semantic_class_weights", torch.ones(config.semantic_classes), persistent=False)

    def encode(
        self,
        patch: torch.Tensor,
        distance: torch.Tensor,
        actions: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        map_features = self.map_encoder(torch.cat([patch, distance], dim=1))
        embedded = self.action_embedding(actions)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.action_encoder(packed)
        latent = self.to_latent(torch.cat([map_features, hidden[-1]], dim=-1))
        distances = (
            latent.square().sum(dim=1, keepdim=True)
            + self.codebook.weight.square().sum(dim=1)[None]
            - 2 * latent @ self.codebook.weight.t()
        )
        codes = distances.argmin(dim=1)
        quantized = self.codebook(codes)
        return latent, quantized, codes

    def _targets(self, actions: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = actions.shape[0]
        targets = torch.full((batch, self.config.max_len), -100, dtype=torch.long, device=actions.device)
        for i in range(batch):
            length = min(int(lengths[i]), self.config.max_len)
            if length:
                targets[i, :length] = actions[i, :length]
        return targets, lengths.clamp(1, self.config.max_len).to(torch.long) - 1

    def _static_safety_loss(
        self, patch: torch.Tensor, logits: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """Penalize unsafe probability mass at each ground-truth prefix.

        This is a training regularizer only.  It does not change the raw
        decoder output or rely on the deterministic safety projection used by
        the online controller.
        """
        batch, steps, _ = logits.shape
        height, width = patch.shape[-2:]
        deltas = torch.tensor(
            [ACTION_TO_DELTA[action] for action in range(NUM_ACTIONS)], device=patch.device, dtype=torch.long
        )
        position = torch.tensor([height // 2, width // 2], device=patch.device, dtype=torch.long).expand(batch, -1).clone()
        safe = torch.zeros((batch, steps, NUM_ACTIONS), dtype=torch.bool, device=patch.device)
        supervised = torch.zeros((batch, steps), dtype=torch.bool, device=patch.device)
        active = torch.arange(steps, device=patch.device)[None] < lengths[:, None]
        batch_index = torch.arange(batch, device=patch.device)[:, None]
        for step in range(steps):
            visible = (
                (position[:, 0] >= 0)
                & (position[:, 0] < height)
                & (position[:, 1] >= 0)
                & (position[:, 1] < width)
            )
            destinations = position[:, None, :] + deltas[None, :, :]
            inside = (
                (destinations[..., 0] >= 0)
                & (destinations[..., 0] < height)
                & (destinations[..., 1] >= 0)
                & (destinations[..., 1] < width)
            )
            safe_x = destinations[..., 0].clamp(0, height - 1)
            safe_y = destinations[..., 1].clamp(0, width - 1)
            safe[:, step] = inside & (patch[:, 0][batch_index, safe_x, safe_y] <= 0.5)
            # Leaving the local field is unknown, not a static collision.  Do
            # not train the decoder to avoid valid expert continuations beyond
            # the patch; later steps are unsupervised once the position leaves.
            safe[:, step] |= ~inside
            safe[:, step, 0] = True
            supervised[:, step] = active[:, step] & visible
            selected = actions[:, step].clamp(0, NUM_ACTIONS - 1)
            position = torch.where(active[:, step, None], position + deltas[selected], position)
        safe_probability = (logits.softmax(dim=-1) * safe).sum(dim=-1).clamp_min(1e-8)
        return (-(safe_probability.log()) * supervised).sum() / supervised.sum().clamp_min(1)

    def _rollout_static_safety_loss(
        self, patch: torch.Tensor, logits: torch.Tensor, predicted_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Train safety on the decoder's own detached parallel rollout.

        The position trace uses argmax actions only to select a static-map
        supervision mask; gradients flow solely through the original logits.
        Unlike post-processing, this does not modify a decoded action at
        inference time and therefore measures genuine raw decoder safety.
        """
        batch, steps, _ = logits.shape
        height, width = patch.shape[-2:]
        deltas = torch.tensor(
            [ACTION_TO_DELTA[action] for action in range(NUM_ACTIONS)], device=patch.device, dtype=torch.long
        )
        position = torch.tensor([height // 2, width // 2], device=patch.device, dtype=torch.long).expand(batch, -1).clone()
        selected_actions = logits.detach().argmax(dim=-1)
        safe = torch.zeros((batch, steps, NUM_ACTIONS), dtype=torch.bool, device=patch.device)
        supervised = torch.zeros((batch, steps), dtype=torch.bool, device=patch.device)
        active = torch.arange(steps, device=patch.device)[None] < predicted_lengths[:, None]
        batch_index = torch.arange(batch, device=patch.device)[:, None]
        for step in range(steps):
            visible = (
                (position[:, 0] >= 0)
                & (position[:, 0] < height)
                & (position[:, 1] >= 0)
                & (position[:, 1] < width)
            )
            destinations = position[:, None, :] + deltas[None, :, :]
            inside = (
                (destinations[..., 0] >= 0)
                & (destinations[..., 0] < height)
                & (destinations[..., 1] >= 0)
                & (destinations[..., 1] < width)
            )
            safe_x = destinations[..., 0].clamp(0, height - 1)
            safe_y = destinations[..., 1].clamp(0, width - 1)
            safe[:, step] = inside & (patch[:, 0][batch_index, safe_x, safe_y] <= 0.5)
            safe[:, step] |= ~inside
            safe[:, step, 0] = True
            supervised[:, step] = active[:, step] & visible
            chosen = selected_actions[:, step]
            chosen_safe = safe[torch.arange(batch, device=patch.device), step, chosen]
            position = torch.where(
                (active[:, step] & chosen_safe)[:, None], position + deltas[chosen], position
            )
        safe_probability = (logits.softmax(dim=-1) * safe).sum(dim=-1).clamp_min(1e-8)
        return (-(safe_probability.log()) * supervised).sum() / supervised.sum().clamp_min(1)

    def _unsafe_action_margin_loss(
        self, patch: torch.Tensor, logits: torch.Tensor, predicted_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Only repair argmax decisions that are statically illegal.

        Broad probability-mass regularisation can change already-correct
        actions.  This margin loss leaves every currently legal argmax action
        untouched and raises the best legal alternative above an illegal
        choice on the decoder's own (detached) trajectory.
        """
        batch, steps, _ = logits.shape
        height, width = patch.shape[-2:]
        deltas = torch.tensor(
            [ACTION_TO_DELTA[action] for action in range(NUM_ACTIONS)], device=patch.device, dtype=torch.long
        )
        position = torch.tensor([height // 2, width // 2], device=patch.device, dtype=torch.long).expand(batch, -1).clone()
        selected_actions = logits.detach().argmax(dim=-1)
        active = torch.arange(steps, device=patch.device)[None] < predicted_lengths[:, None]
        batch_index = torch.arange(batch, device=patch.device)
        alive = torch.ones(batch, dtype=torch.bool, device=patch.device)
        losses = []
        for step in range(steps):
            visible = (
                (position[:, 0] >= 0)
                & (position[:, 0] < height)
                & (position[:, 1] >= 0)
                & (position[:, 1] < width)
            )
            destinations = position[:, None, :] + deltas[None, :, :]
            inside = (
                (destinations[..., 0] >= 0)
                & (destinations[..., 0] < height)
                & (destinations[..., 1] >= 0)
                & (destinations[..., 1] < width)
            )
            safe_x = destinations[..., 0].clamp(0, height - 1)
            safe_y = destinations[..., 1].clamp(0, width - 1)
            safe = inside & (patch[:, 0][batch_index[:, None], safe_x, safe_y] <= 0.5)
            safe |= ~inside
            safe[:, 0] = True
            chosen = selected_actions[:, step]
            invalid = active[:, step] & alive & visible & ~safe[batch_index, chosen]
            if invalid.any():
                best_safe = logits[:, step].masked_fill(~safe, -torch.inf).max(dim=-1).values
                chosen_logits = logits[batch_index, step, chosen]
                losses.append(F.softplus(chosen_logits[invalid] - best_safe[invalid]))
            # Preserve the raw predicted trajectory until its first collision;
            # later positions cannot provide meaningful local-map supervision.
            alive &= ~(visible & ~safe[batch_index, chosen])
            can_advance = active[:, step] & alive
            position = torch.where(can_advance[:, None], position + deltas[chosen], position)
        return torch.cat(losses).mean() if losses else logits.new_zeros(())

    def _decoder_context(
        self,
        patch: torch.Tensor,
        distance: torch.Tensor,
        quantized: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        map_input = torch.cat([patch, distance], dim=1)
        map_features, spatial = self.map_encoder.forward_with_spatial(map_input)
        memory = self.decoder_memory_projection(spatial.permute(0, 2, 3, 1).flatten(1, 2))
        rows = self.decoder_memory_row(torch.arange(spatial.shape[-2], device=spatial.device))
        cols = self.decoder_memory_col(torch.arange(spatial.shape[-1], device=spatial.device))
        memory = memory + (rows[:, None] + cols[None, :]).reshape(1, -1, rows.shape[-1])
        return self.decoder_context(torch.cat([quantized, map_features], dim=-1)), memory

    def _decode_from_context(
        self, context: torch.Tensor, memory: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode all positions jointly from a code/map token and queries.

        Sequence element 0 is the fused code+map token.  Elements 1..L are
        position queries with the same conditioning added.  No causal mask is
        used: action positions may reason jointly about turns and segment
        shape, while the sole length head reads the updated conditioning token.
        """
        steps = self.config.max_len
        positions = self.position_embedding(torch.arange(steps, device=context.device))[None]
        queries = context[:, None] + positions
        tokens = torch.cat([context[:, None], queries], dim=1)
        decoded = self.decoder_transformer(tokens, memory)
        decoded = self.decoder_norm(decoded)
        return self.output(decoded[:, 1:]), self.length_head(decoded[:, 0])

    def decode_outputs(
        self,
        patch: torch.Tensor,
        distance: torch.Tensor,
        quantized: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict all actions and the sole sequence-length decision at once."""
        context, memory = self._decoder_context(patch, distance, quantized)
        action_logits, length_logits = self._decode_from_context(context, memory)
        # A code carries a coarse duration prior in addition to the map-aware
        # position-query prediction.  This is still one independent length
        # decision, not an EOS/continuation mechanism.
        code_distances = torch.cdist(quantized, self.codebook.weight).square()
        codes = code_distances.argmin(dim=-1)
        return action_logits, length_logits + self.code_length_logits[codes]

    def forward(
        self,
        patch: torch.Tensor,
        distance: torch.Tensor,
        actions: torch.Tensor,
        lengths: torch.Tensor,
        semantics: torch.Tensor | None = None,
        quantize: bool = True,
        compute_safety: bool = False,
    ) -> dict[str, torch.Tensor]:
        latent, quantized, codes = self.encode(patch, distance, actions, lengths)
        straight_through = latent + (quantized - latent).detach() if quantize else latent
        targets, length_targets = self._targets(actions, lengths)
        logits, length_logits = self.decode_outputs(patch, distance, straight_through)
        reconstruction = F.cross_entropy(logits.reshape(-1, NUM_ACTIONS), targets.reshape(-1), ignore_index=-100)
        length_loss = F.cross_entropy(length_logits, length_targets)
        if compute_safety:
            static_safety_loss = self._static_safety_loss(patch, logits, actions, lengths)
            rollout_static_safety_loss = self._rollout_static_safety_loss(
                patch, logits, length_logits.detach().argmax(dim=-1).add(1)
            )
            unsafe_action_margin_loss = self._unsafe_action_margin_loss(
                patch, logits, length_logits.detach().argmax(dim=-1).add(1)
            )
        else:
            static_safety_loss = logits.new_zeros(())
            rollout_static_safety_loss = logits.new_zeros(())
            unsafe_action_margin_loss = logits.new_zeros(())
        codebook_loss = F.mse_loss(quantized, latent.detach()) if quantize else latent.new_zeros(())
        commitment = F.mse_loss(latent, quantized.detach()) if quantize else latent.new_zeros(())
        distances = torch.cdist(latent, self.codebook.weight).square()
        mean_assignment = torch.softmax(-distances, dim=-1).mean(dim=0)
        uniform_kl = (
            mean_assignment
            * (mean_assignment.clamp_min(1e-8).log() + torch.log(torch.tensor(float(self.config.codebook_size), device=patch.device)))
        ).sum()
        assignment_logits = -distances / self.config.code_semantic_temperature
        soft_assignment = assignment_logits.softmax(dim=-1)
        # Attribute supervision must shape the hard code used at inference.
        # This straight-through assignment keeps a differentiable path to the
        # latent/codebook but evaluates as exactly one code row.
        hard_assignment = F.one_hot(codes, num_classes=self.config.codebook_size).to(latent.dtype)
        attribute_assignment = hard_assignment + soft_assignment - soft_assignment.detach()
        code_semantic_logits = attribute_assignment @ self.code_semantic_logits
        code_length_logits = attribute_assignment @ self.code_length_logits
        semantic_logits = self.semantic_head(straight_through) + code_semantic_logits
        semantic_loss = F.cross_entropy(semantic_logits, semantics, weight=self.semantic_class_weights) if semantics is not None else latent.new_zeros(())
        code_semantic_loss = (
            F.cross_entropy(code_semantic_logits, semantics, weight=self.semantic_class_weights)
            if semantics is not None
            else latent.new_zeros(())
        )
        code_length_loss = F.cross_entropy(code_length_logits, length_targets)
        loss = (
            self.config.reconstruction_weight * reconstruction
            + codebook_loss
            + self.config.commitment_beta * commitment
            + (self.config.diversity_weight * uniform_kl if quantize else 0.0)
            + self.config.semantic_weight * semantic_loss
            + self.config.length_weight * length_loss
            + self.config.code_semantic_weight * code_semantic_loss
            + self.config.code_length_weight * code_length_loss
        )
        return {
            "loss": loss,
            "reconstruction_loss": reconstruction,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment,
            "diversity_loss": uniform_kl,
            "semantic_loss": semantic_loss,
            "code_semantic_loss": code_semantic_loss,
            "code_length_loss": code_length_loss,
            "length_loss": length_loss,
            "static_safety_loss": static_safety_loss,
            "rollout_static_safety_loss": rollout_static_safety_loss,
            "unsafe_action_margin_loss": unsafe_action_margin_loss,
            "length_logits": length_logits,
            "length_targets": length_targets,
            "semantic_logits": semantic_logits,
            "logits": logits,
            "targets": targets,
            "codes": codes,
            "latent": latent,
        }

    @torch.no_grad()
    def encode_codes(
        self,
        patch: torch.Tensor,
        distance: torch.Tensor,
        actions: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        return self.encode(patch, distance, actions, lengths)[2]

    @torch.no_grad()
    def decode_codes(
        self,
        patch: torch.Tensor,
        distance: torch.Tensor,
        codes: torch.Tensor,
        static_safe: bool = False,
    ) -> list[list[int]]:
        quantized = self.codebook(codes)
        logits, length_logits = self.decode_outputs(patch, distance, quantized)
        lengths = length_logits.argmax(dim=-1).add_(1)
        actions_out = logits.argmax(dim=-1)
        if not static_safe:
            return [actions_out[index, : int(length)].tolist() for index, length in enumerate(lengths.tolist())]

        # The model is parallel: this deterministic legality pass does not
        # feed an action back to the decoder and therefore cannot accumulate
        # autoregressive prediction error.
        batch, height, width = patch.shape[0], patch.shape[-2], patch.shape[-1]
        positions = torch.tensor([height // 2, width // 2], device=patch.device, dtype=torch.long).expand(batch, -1).clone()
        deltas = torch.tensor([ACTION_TO_DELTA[action] for action in range(NUM_ACTIONS)], device=patch.device, dtype=torch.long)
        batch_index = torch.arange(batch, device=patch.device)[:, None]
        for step in range(self.config.max_len):
            destinations = positions[:, None, :] + deltas[None, :, :]
            inside = (
                (destinations[..., 0] >= 0)
                & (destinations[..., 0] < height)
                & (destinations[..., 1] >= 0)
                & (destinations[..., 1] < width)
            )
            safe_x = destinations[..., 0].clamp(0, height - 1)
            safe_y = destinations[..., 1].clamp(0, width - 1)
            free = ~inside | (patch[:, 0][batch_index, safe_x, safe_y] <= 0.5)
            free[:, 0] = True  # WAIT is always statically legal.
            selected = logits[:, step].masked_fill(~free, -torch.inf).argmax(dim=-1)
            actions_out[:, step] = selected
            active = step < lengths
            positions = torch.where(active[:, None], positions + deltas[selected], positions)
        return [actions_out[index, : int(length)].tolist() for index, length in enumerate(lengths.tolist())]

    def checkpoint(self) -> dict:
        return {"config": asdict(self.config), "state_dict": self.state_dict()}


@dataclass(frozen=True)
class PolicyConfig:
    codebook_size: int
    hidden_dim: int = 96
    history_length: int = 4
    num_heads: int = 4
    num_layers: int = 2
    feedforward_dim: int = 384
    dropout: float = 0.1
    # Number of previous environment ticks fused into one recency-weighted
    # occupancy channel. Zero keeps legacy three-channel checkpoints valid.
    motion_history_ticks: int = 0


class TokenPolicy(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        if h % config.num_heads:
            raise ValueError("policy hidden_dim must be divisible by num_heads")
        # A single stride keeps a compact 6x6 spatial token grid for an 11x11
        # POGEMA patch. Walls, occupancy and cost-to-go geometry remain
        # individually addressable by attention.
        self.map_backbone = nn.Sequential(
            nn.Conv2d(4 if config.motion_history_ticks > 0 else 3, 48, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(48, h, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.row_embedding = nn.Embedding(32, h)
        self.col_embedding = nn.Embedding(32, h)
        self.type_embedding = nn.Embedding(4, h)  # map, goal, history, cls
        self.cls_token = nn.Parameter(torch.zeros(1, 1, h))
        nn.init.normal_(self.cls_token, std=0.02)
        self.goal = nn.Sequential(nn.Linear(2, h), nn.ReLU(), nn.Linear(h, h))
        # codebook_size is reserved for online fallback actions.
        self.history_code = nn.Embedding(config.codebook_size + 1, h)
        self.history_meta = nn.Sequential(nn.Linear(6, h), nn.ReLU(), nn.Linear(h, h))
        self.history_age = nn.Embedding(config.history_length, h)
        layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(h)
        self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(h, config.codebook_size))

    def _map_input(
        self,
        patch: torch.Tensor,
        dynamic: torch.Tensor,
        distance: torch.Tensor,
        motion: torch.Tensor | None = None,
    ) -> torch.Tensor:
        channels = [patch, dynamic]
        if self.config.motion_history_ticks > 0:
            if motion is None:
                motion = torch.zeros_like(dynamic)
            channels.append(motion)
        channels.append(distance)
        return torch.cat(channels, dim=1)

    def encode_map(self, map_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return spatial tokens and their pooled summary for history caching."""
        features = self.map_backbone(map_input)
        batch, hidden, rows, cols = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        row = self.row_embedding(torch.arange(rows, device=features.device))
        col = self.col_embedding(torch.arange(cols, device=features.device))
        position = (row[:, None, :] + col[None, :, :]).reshape(1, rows * cols, hidden)
        tokens = tokens + position + self.type_embedding.weight[0]
        return tokens, features.mean(dim=(2, 3))

    def _history_tokens(
        self,
        features: torch.Tensor,
        codes: torch.Tensor,
        metadata: torch.Tensor,
    ) -> torch.Tensor:
        # History is oldest -> newest. The relative-age embedding is explicit
        # because self-attention itself is permutation invariant.
        history = self.config.history_length
        if features.shape[1] != history:
            raise ValueError(f"expected {history} history items, got {features.shape[1]}")
        ages = self.history_age(torch.arange(history, device=features.device))[None]
        return features + self.history_code(codes) + self.history_meta(metadata) + ages + self.type_embedding.weight[2]

    def _forward_encoded(
        self,
        spatial_tokens: torch.Tensor,
        current_summary: torch.Tensor,
        goal_delta: torch.Tensor,
        history_features: torch.Tensor | None,
        history_codes: torch.Tensor | None,
        history_metadata: torch.Tensor | None,
        history_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch = spatial_tokens.shape[0]
        h = self.config.hidden_dim
        cls = self.cls_token.expand(batch, -1, -1) + self.type_embedding.weight[3]
        goal = self.goal(goal_delta).unsqueeze(1) + self.type_embedding.weight[1]
        history = self.config.history_length
        if history_features is None:
            history_features = torch.zeros((batch, history, h), device=spatial_tokens.device, dtype=spatial_tokens.dtype)
        if history_codes is None:
            history_codes = torch.zeros((batch, history), device=spatial_tokens.device, dtype=torch.long)
        if history_metadata is None:
            history_metadata = torch.zeros((batch, history, 6), device=spatial_tokens.device, dtype=spatial_tokens.dtype)
        if history_mask is None:
            history_mask = torch.ones((batch, history), device=spatial_tokens.device, dtype=torch.bool)
        tokens = torch.cat([cls, spatial_tokens, goal, self._history_tokens(history_features, history_codes, history_metadata)], dim=1)
        padding = torch.cat(
            [
                torch.zeros((batch, 1 + spatial_tokens.shape[1] + 1), device=spatial_tokens.device, dtype=torch.bool),
                history_mask.bool(),
            ],
            dim=1,
        )
        encoded = self.transformer(tokens, src_key_padding_mask=padding)
        return self.head(self.norm(encoded[:, 0]))

    def forward(
        self,
        patch: torch.Tensor,
        goal_delta: torch.Tensor,
        dynamic: torch.Tensor,
        distance: torch.Tensor,
        history_patches: torch.Tensor | None = None,
        history_codes: torch.Tensor | None = None,
        history_metadata: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        motion: torch.Tensor | None = None,
        return_summary: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        map_input = self._map_input(patch, dynamic, distance, motion)
        spatial, summary = self.encode_map(map_input)
        history_features = None
        if history_patches is not None:
            batch, count, channels, rows, cols = history_patches.shape
            expected = 4 if self.config.motion_history_ticks > 0 else 3
            if channels != expected:
                raise ValueError(f"history has {channels} channels, expected {expected}")
            _, history_features = self.encode_map(history_patches.reshape(batch * count, channels, rows, cols))
            history_features = history_features.reshape(batch, count, -1)
        logits = self._forward_encoded(
            spatial, summary, goal_delta, history_features, history_codes, history_metadata, history_mask
        )
        return (logits, summary) if return_summary else logits

    def forward_with_cached_history(
        self,
        patch: torch.Tensor,
        goal_delta: torch.Tensor,
        dynamic: torch.Tensor,
        distance: torch.Tensor,
        history_features: torch.Tensor,
        history_codes: torch.Tensor,
        history_metadata: torch.Tensor,
        history_mask: torch.Tensor,
        motion: torch.Tensor | None = None,
        return_summary: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        spatial, summary = self.encode_map(self._map_input(patch, dynamic, distance, motion))
        logits = self._forward_encoded(
            spatial, summary, goal_delta, history_features, history_codes, history_metadata, history_mask
        )
        return (logits, summary) if return_summary else logits

    def checkpoint(self) -> dict:
        return {"config": asdict(self.config), "state_dict": self.state_dict()}


def load_tokenizer(path: str, device: torch.device | str = "cpu") -> ConditionalVQVAE:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") == "deterministic_spatial_tokenizer":
        from .dynamic_models import load_dynamic_tokenizer
        return load_dynamic_tokenizer(path, device)
    if checkpoint.get("architecture") in {
        "dynamic_dual", "asymmetric_intent_tokenizer_v1", "asymmetric_spatial_tokenizer_v2",
    }:
        raise ValueError("legacy dynamic tokenizer is incompatible; retrain the tokenizer")
    model = ConditionalVQVAE(TokenizerConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def load_policy(path: str, device: torch.device | str = "cpu") -> TokenPolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") == "deterministic_spatial_policy":
        from .dynamic_models import load_dynamic_policy
        return load_dynamic_policy(path, device)
    if checkpoint.get("architecture") in {
        "dynamic_dual_gaussian_policy", "decision_spatial_gaussian_policy_v1",
        "decision_spatial_gaussian_policy_v2",
    } or str(checkpoint.get("architecture", "")).startswith("dynamic_dual"):
        raise ValueError("legacy dynamic policy is incompatible; rerun train-policy")
    model = TokenPolicy(PolicyConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def initialize_motion_policy(path: str, motion_history_ticks: int, device: torch.device | str = "cpu") -> TokenPolicy:
    """Expand a legacy policy with a zero-initialized motion input channel.

    Zero initialization makes the migrated model exactly reproduce the old
    policy until supervised warm-up learns to use motion history.
    """
    if motion_history_ticks <= 0:
        return load_policy(path, device)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    source_config = PolicyConfig(**checkpoint["config"])
    target_config = PolicyConfig(**{**asdict(source_config), "motion_history_ticks": int(motion_history_ticks)})
    model = TokenPolicy(target_config)
    state = checkpoint["state_dict"]
    key = "map_backbone.0.weight"
    source_weight = state[key]
    target_weight = model.state_dict()[key]
    if source_weight.shape[1] == 3 and target_weight.shape[1] == 4:
        expanded = torch.zeros_like(target_weight)
        # Preserve the old [static, occupancy, distance] semantics while
        # inserting motion before distance.
        expanded[:, :2] = source_weight[:, :2]
        expanded[:, 3] = source_weight[:, 2]
        state = dict(state)
        state[key] = expanded
    model.load_state_dict(state)
    return model.to(device)
