from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .constants import ACTION_TO_DELTA, BOS, DECODER_VOCAB, EOS


@dataclass(frozen=True)
class TokenizerConfig:
    codebook_size: int = 32
    embedding_dim: int = 48
    hidden_dim: int = 96
    max_len: int = 8
    commitment_beta: float = 0.25
    diversity_weight: float = 0.1
    semantic_classes: int = 6
    semantic_weight: float = 0.2
    # ``parallel`` is retained so checkpoints produced before autoregressive
    # decoding can still be loaded.  New experiments should use
    # ``autoregressive``.
    decoder_type: str = "parallel"
    continuation_weight: float = 0.5


class MapEncoder(nn.Module):
    def __init__(self, output_dim: int, channels: int = 1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(channels, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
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


class ConditionalVQVAE(nn.Module):
    def __init__(self, config: TokenizerConfig):
        super().__init__()
        self.config = config
        h, d = config.hidden_dim, config.embedding_dim
        self.map_encoder = MapEncoder(h)
        self.action_embedding = nn.Embedding(5, 24)
        self.action_encoder = nn.GRU(24, h, batch_first=True)
        self.to_latent = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, d))
        self.codebook = nn.Embedding(config.codebook_size, d)
        nn.init.uniform_(self.codebook.weight, -1.0 / config.codebook_size, 1.0 / config.codebook_size)
        self.decoder_context = nn.Sequential(nn.Linear(d + h, h), nn.Tanh())
        self.position_embedding = nn.Embedding(config.max_len + 1, h)
        self.decoder = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.output = nn.Linear(h, DECODER_VOCAB)
        if config.decoder_type not in {"parallel", "autoregressive"}:
            raise ValueError(f"unsupported decoder_type={config.decoder_type}")
        if config.decoder_type == "autoregressive":
            # Inputs are BOS or a previous action; EOS is included only for a
            # complete vocabulary and is never needed as a teacher-forced prefix.
            self.decoder_input_embedding = nn.Embedding(BOS + 1, h)
            self.decoder_gru = nn.GRU(h, h, batch_first=True)
            self.continuation_head = nn.Linear(h, 1)
        self.semantic_head = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, config.semantic_classes))
        self.register_buffer("semantic_class_weights", torch.ones(config.semantic_classes), persistent=False)

    def encode(self, patch: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        map_features = self.map_encoder(patch)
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
        steps = self.config.max_len + 1
        targets = torch.full((batch, steps), -100, dtype=torch.long, device=actions.device)
        inputs = torch.full((batch, steps), BOS, dtype=torch.long, device=actions.device)
        for i in range(batch):
            length = min(int(lengths[i]), self.config.max_len)
            if length:
                targets[i, :length] = actions[i, :length]
                if length > 1:
                    inputs[i, 1:length] = actions[i, : length - 1]
            targets[i, length] = EOS
            if length:
                inputs[i, length] = actions[i, length - 1]
        return inputs, targets

    def decode_logits(self, patch: torch.Tensor, quantized: torch.Tensor, decoder_inputs: torch.Tensor | None = None) -> torch.Tensor:
        map_features = self.map_encoder(patch)
        context = self.decoder_context(torch.cat([quantized, map_features], dim=-1))
        steps = self.config.max_len + 1
        if self.config.decoder_type == "autoregressive":
            if decoder_inputs is None:
                decoder_inputs = torch.full((patch.shape[0], steps), BOS, dtype=torch.long, device=patch.device)
            positions = self.position_embedding(torch.arange(steps, device=patch.device))[None]
            embedded = self.decoder_input_embedding(decoder_inputs) + positions
            decoded, _ = self.decoder_gru(embedded, context.unsqueeze(0))
            return self.output(decoded)
        positions = self.position_embedding(torch.arange(steps, device=patch.device))[None].expand(patch.shape[0], -1, -1)
        repeated_context = context[:, None].expand(-1, steps, -1)
        decoded = self.decoder(torch.cat([repeated_context, positions], dim=-1))
        return self.output(decoded)

    def _continuation_logits(self, patch: torch.Tensor, quantized: torch.Tensor, decoder_inputs: torch.Tensor) -> torch.Tensor:
        """Return a distinct continue-vs-stop logit for autoregressive decoding."""
        if self.config.decoder_type != "autoregressive":
            return torch.zeros(decoder_inputs.shape, dtype=quantized.dtype, device=quantized.device)
        map_features = self.map_encoder(patch)
        context = self.decoder_context(torch.cat([quantized, map_features], dim=-1))
        steps = decoder_inputs.shape[1]
        positions = self.position_embedding(torch.arange(steps, device=patch.device))[None]
        embedded = self.decoder_input_embedding(decoder_inputs) + positions
        decoded, _ = self.decoder_gru(embedded, context.unsqueeze(0))
        return self.continuation_head(decoded).squeeze(-1)

    def forward(self, patch: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor, semantics: torch.Tensor | None = None, quantize: bool = True) -> dict[str, torch.Tensor]:
        latent, quantized, codes = self.encode(patch, actions, lengths)
        straight_through = latent + (quantized - latent).detach() if quantize else latent
        decoder_inputs, targets = self._targets(actions, lengths)
        logits = self.decode_logits(patch, straight_through, decoder_inputs)
        reconstruction = F.cross_entropy(logits.reshape(-1, DECODER_VOCAB), targets.reshape(-1), ignore_index=-100)
        continuation_targets = ((targets >= 0) & (targets != EOS)).to(logits.dtype)
        continuation_mask = targets != -100
        continuation_logits = self._continuation_logits(patch, straight_through, decoder_inputs)
        if self.config.decoder_type == "autoregressive":
            continuation_loss = F.binary_cross_entropy_with_logits(
                continuation_logits[continuation_mask], continuation_targets[continuation_mask]
            )
        else:
            continuation_loss = logits.new_zeros(())
        codebook_loss = F.mse_loss(quantized, latent.detach()) if quantize else latent.new_zeros(())
        commitment = F.mse_loss(latent, quantized.detach()) if quantize else latent.new_zeros(())
        distances = torch.cdist(latent, self.codebook.weight).square()
        mean_assignment = torch.softmax(-distances, dim=-1).mean(dim=0)
        uniform_kl = (
            mean_assignment
            * (mean_assignment.clamp_min(1e-8).log() + torch.log(torch.tensor(float(self.config.codebook_size), device=patch.device)))
        ).sum()
        semantic_logits = self.semantic_head(straight_through)
        semantic_loss = F.cross_entropy(semantic_logits, semantics, weight=self.semantic_class_weights) if semantics is not None else latent.new_zeros(())
        loss = (
            reconstruction
            + codebook_loss
            + self.config.commitment_beta * commitment
            + (self.config.diversity_weight * uniform_kl if quantize else 0.0)
            + self.config.semantic_weight * semantic_loss
            + self.config.continuation_weight * continuation_loss
        )
        return {
            "loss": loss,
            "reconstruction_loss": reconstruction,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment,
            "diversity_loss": uniform_kl,
            "semantic_loss": semantic_loss,
            "continuation_loss": continuation_loss,
            "continuation_logits": continuation_logits,
            "continuation_targets": continuation_targets,
            "semantic_logits": semantic_logits,
            "logits": logits,
            "targets": targets,
            "codes": codes,
            "latent": latent,
        }

    @torch.no_grad()
    def encode_codes(self, patch: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.encode(patch, actions, lengths)[2]

    @torch.no_grad()
    def decode_codes(self, patch: torch.Tensor, codes: torch.Tensor, static_safe: bool = False) -> list[list[int]]:
        quantized = self.codebook(codes)
        if self.config.decoder_type == "autoregressive":
            return self._decode_autoregressive(patch, quantized, static_safe)
        tokens = self.decode_logits(patch, quantized).argmax(dim=-1).tolist()
        if static_safe:
            logits = self.decode_logits(patch, quantized)
            tokens = []
            radius_x, radius_y = patch.shape[-2] // 2, patch.shape[-1] // 2
            for index, row in enumerate(logits):
                x, y = radius_x, radius_y
                sequence: list[int] = []
                for scores in row:
                    selected = EOS
                    for token in scores.argsort(descending=True).tolist():
                        if token == EOS:
                            selected = EOS
                            break
                        dx, dy = ACTION_TO_DELTA[int(token)]
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < patch.shape[-2] and 0 <= ny < patch.shape[-1] and float(patch[index, 0, nx, ny]) <= 0.5:
                            selected = int(token)
                            x, y = nx, ny
                            break
                    if selected == EOS:
                        break
                    sequence.append(selected)
                    if len(sequence) >= self.config.max_len:
                        break
                tokens.append(sequence)
            return tokens
        sequences: list[list[int]] = [[] for _ in range(patch.shape[0])]
        for i, row in enumerate(tokens):
            for token in row:
                if token == EOS:
                    break
                if token < EOS and len(sequences[i]) < self.config.max_len:
                    sequences[i].append(int(token))
        return sequences

    @torch.no_grad()
    def _decode_autoregressive(self, patch: torch.Tensor, quantized: torch.Tensor, static_safe: bool) -> list[list[int]]:
        """Vectorised autoregressive decode with a static-map hard mask.

        The sequence recurrence is necessarily step-wise, but each step picks
        legal actions for every candidate in one tensor operation. This avoids
        per-sample argsort/tolist/Python loops in the top-k decoder path.
        """
        map_features = self.map_encoder(patch)
        hidden = self.decoder_context(torch.cat([quantized, map_features], dim=-1)).unsqueeze(0)
        batch, height, width = patch.shape[0], patch.shape[-2], patch.shape[-1]
        previous = torch.full((batch,), BOS, dtype=torch.long, device=patch.device)
        active = torch.ones(batch, dtype=torch.bool, device=patch.device)
        positions = torch.tensor([height // 2, width // 2], device=patch.device, dtype=torch.long).expand(batch, -1).clone()
        deltas = torch.tensor([ACTION_TO_DELTA[action] for action in range(EOS)], device=patch.device, dtype=torch.long)
        actions_out = torch.zeros((batch, self.config.max_len), device=patch.device, dtype=torch.long)
        emitted = torch.zeros((batch, self.config.max_len), device=patch.device, dtype=torch.bool)
        batch_index = torch.arange(batch, device=patch.device)[:, None]
        for step in range(self.config.max_len):
            embedded = self.decoder_input_embedding(previous) + self.position_embedding.weight[step]
            decoded, hidden = self.decoder_gru(embedded[:, None], hidden)
            action_logits = self.output(decoded[:, 0])
            continue_logits = self.continuation_head(decoded[:, 0]).squeeze(-1)
            emit = active & (torch.sigmoid(continue_logits) >= 0.5)
            logits = action_logits[:, :EOS]
            if static_safe:
                destinations = positions[:, None, :] + deltas[None, :, :]
                inside = (
                    (destinations[..., 0] >= 0)
                    & (destinations[..., 0] < height)
                    & (destinations[..., 1] >= 0)
                    & (destinations[..., 1] < width)
                )
                safe_x = destinations[..., 0].clamp(0, height - 1)
                safe_y = destinations[..., 1].clamp(0, width - 1)
                free = inside & (patch[:, 0][batch_index, safe_x, safe_y] <= 0.5)
                # Waiting preserves the current position and remains legal.
                free[:, 0] = True
                logits = logits.masked_fill(~free, -torch.inf)
            selected = logits.argmax(dim=-1)
            actions_out[:, step] = selected
            emitted[:, step] = emit
            selected_destinations = positions + deltas[selected]
            positions = torch.where(emit[:, None], selected_destinations, positions)
            previous = torch.where(emit, selected, previous)
            active = emit
            if not bool(active.any()):
                break
        lengths = emitted.sum(dim=-1).tolist()
        return [actions_out[index, : int(length)].tolist() for index, length in enumerate(lengths)]

    def checkpoint(self) -> dict:
        return {"config": asdict(self.config), "state_dict": self.state_dict()}


@dataclass(frozen=True)
class PolicyConfig:
    codebook_size: int
    hidden_dim: int = 96
    map_channels: int = 3
    history_length: int = 4
    num_heads: int = 4
    num_layers: int = 2
    feedforward_dim: int = 384
    dropout: float = 0.1


class TokenPolicy(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config
        h = config.hidden_dim
        if h % config.num_heads:
            raise ValueError("policy hidden_dim must be divisible by num_heads")
        # A single stride keeps a compact 6x6 spatial token grid for an 11x11
        # POGEMA patch. Unlike the former pooled MapEncoder, walls, occupancy
        # and route geometry remain individually addressable by attention.
        self.map_backbone = nn.Sequential(
            nn.Conv2d(config.map_channels, 48, 3, padding=1),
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
        dynamic: torch.Tensor | None,
        route: torch.Tensor | None,
        distance: torch.Tensor | None,
    ) -> torch.Tensor:
        if dynamic is None:
            dynamic = torch.zeros((patch.shape[0], 2, patch.shape[-2], patch.shape[-1]), device=patch.device, dtype=patch.dtype)
        if self.config.map_channels == 3:
            return torch.cat([patch, dynamic], dim=1)
        if self.config.map_channels == 5:
            if route is None:
                route = torch.zeros_like(patch)
            if distance is None:
                distance = torch.zeros_like(patch)
            return torch.cat([patch, dynamic, route, distance], dim=1)
        raise ValueError(f"unsupported map_channels={self.config.map_channels}")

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
        dynamic: torch.Tensor | None = None,
        route: torch.Tensor | None = None,
        distance: torch.Tensor | None = None,
        executing: torch.Tensor | None = None,
        history_patches: torch.Tensor | None = None,
        history_codes: torch.Tensor | None = None,
        history_metadata: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        return_summary: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        map_input = self._map_input(patch, dynamic, route, distance)
        spatial, summary = self.encode_map(map_input)
        history_features = None
        if history_patches is not None:
            batch, count, channels, rows, cols = history_patches.shape
            if channels != self.config.map_channels:
                raise ValueError(f"history has {channels} channels, expected {self.config.map_channels}")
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
        dynamic: torch.Tensor | None,
        route: torch.Tensor | None,
        distance: torch.Tensor | None,
        history_features: torch.Tensor,
        history_codes: torch.Tensor,
        history_metadata: torch.Tensor,
        history_mask: torch.Tensor,
        return_summary: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        spatial, summary = self.encode_map(self._map_input(patch, dynamic, route, distance))
        logits = self._forward_encoded(
            spatial, summary, goal_delta, history_features, history_codes, history_metadata, history_mask
        )
        return (logits, summary) if return_summary else logits

    def checkpoint(self) -> dict:
        return {"config": asdict(self.config), "state_dict": self.state_dict()}


def load_tokenizer(path: str, device: torch.device | str = "cpu") -> ConditionalVQVAE:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ConditionalVQVAE(TokenizerConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def load_policy(path: str, device: torch.device | str = "cpu") -> TokenPolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = TokenPolicy(PolicyConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
