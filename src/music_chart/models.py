"""Hierarchical encoders trained only with whole-song contrastive alignment.

All masks use True for valid elements. Identifiers are deliberately never read
by either encoder. Bar representations are internal chart features, not targets
of an audio/bar alignment objective.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    hidden_dim: int = 256
    embedding_dim: int = 256
    event_feature_dim: int = 6
    bar_feature_dim: int = 8
    audio_feature_dim: int = 768
    bar_layers: int = 2
    chart_layers: int = 4
    audio_layers: int = 4
    heads: int = 8
    ff_dim: int = 1024
    dropout: float = 0.1
    bar_microbatch_size: int = 64
    checkpoint_bars: bool = False

    def __post_init__(self) -> None:
        for name in (
            "hidden_dim", "embedding_dim", "event_feature_dim",
            "bar_feature_dim", "audio_feature_dim", "bar_layers",
            "chart_layers", "audio_layers", "heads", "ff_dim",
            "bar_microbatch_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


def _position_features(positions: Tensor, width: int) -> Tensor:
    """Sinusoidal features accepting arbitrary, including real-time, positions."""
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=positions.device, dtype=torch.float32)
        * (-math.log(10000.0) / width)
    )
    phase = positions.float().unsqueeze(-1) * frequencies
    result = torch.empty(*positions.shape, width, device=positions.device)
    result[..., 0::2] = phase.sin()
    result[..., 1::2] = phase[..., : width // 2].cos()
    return result


def _transformer(config: ModelConfig, layers: int) -> nn.TransformerEncoder:
    block = nn.TransformerEncoderLayer(
        d_model=config.hidden_dim,
        nhead=config.heads,
        dim_feedforward=config.ff_dim,
        dropout=config.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        block, num_layers=layers, norm=nn.LayerNorm(config.hidden_dim),
        enable_nested_tensor=False,
    )


def _projection(config: ModelConfig) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(config.hidden_dim, 2 * config.hidden_dim),
        nn.GELU(),
        nn.Linear(2 * config.hidden_dim, config.embedding_dim),
    )


def _masked_mean(features: Tensor, valid: Tensor) -> Tensor:
    return features.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1) / (
        valid.sum(dim=1, keepdim=True).clamp_min(1).to(features.dtype)
    )


class MusicChartModel(nn.Module):
    def __init__(self, config: ModelConfig | Mapping[str, Any]) -> None:
        super().__init__()
        if not isinstance(config, ModelConfig):
            config = ModelConfig(**config)
        self.config = config
        width = config.hidden_dim
        self.event_mask_embeddings = nn.ModuleList(
            [nn.Embedding(16, width) for _ in range(3)]
        )
        self.hold_embeddings = nn.ModuleList(
            [nn.Embedding(16, width) for _ in range(2)]
        )
        self.event_features = nn.Sequential(
            nn.Linear(config.event_feature_dim, width), nn.GELU(),
            nn.Linear(width, width),
        )
        self.bar_features = nn.Sequential(
            nn.Linear(config.bar_feature_dim, width), nn.GELU(),
            nn.Linear(width, width),
        )
        self.bar_cls = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.bar_cls, std=0.02)
        self.event_norm = nn.LayerNorm(width)
        self.bar_encoder = _transformer(config, config.bar_layers)
        self.chart_encoder = _transformer(config, config.chart_layers)
        self.chart_projection = _projection(config)
        self.audio_input = nn.Sequential(
            nn.Linear(config.audio_feature_dim, width), nn.LayerNorm(width),
        )
        self.audio_encoder = _transformer(config, config.audio_layers)
        self.audio_projection = _projection(config)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def _encode_bar_microbatch(
        self, masks: Tensor, features: Tensor, valid: Tensor,
        bar_features: Tensor, hold: Tensor,
    ) -> Tensor:
        # Clear padding before embedding/projection, even if its contents are NaN
        # or invalid embedding IDs. Every bar has a valid CLS, including silence.
        masks = masks.masked_fill(~valid.unsqueeze(-1), 0)
        features = features.masked_fill(~valid.unsqueeze(-1), 0)
        events = self.event_features(features)
        for field, embedding in enumerate(self.event_mask_embeddings):
            events = events + embedding(masks[..., field])
        positions = torch.arange(events.shape[1], device=events.device)
        events = self.event_norm(
            events + _position_features(positions, self.config.hidden_dim)
        )
        context = self.bar_features(bar_features)
        for field, embedding in enumerate(self.hold_embeddings):
            context = context + embedding(hold[:, field])
        cls = self.bar_cls.expand(events.shape[0], -1, -1) + context.unsqueeze(1)
        sequence = torch.cat((cls, events), dim=1)
        valid_with_cls = torch.cat(
            (torch.ones_like(valid[:, :1]), valid), dim=1,
        )
        encoded = self.bar_encoder(
            sequence, src_key_padding_mask=~valid_with_cls,
        )
        return encoded[:, 0]

    def _encode_bars(self, batch: Mapping[str, Any]) -> Tensor:
        masks = batch["event_masks"]
        features = batch["event_features"]
        valid = batch["event_mask"].bool()
        metadata, hold = batch["bar_features"], batch["bar_hold"]
        if masks.ndim != 3 or masks.shape[-1] != 3:
            raise ValueError("event_masks must have shape [bars, events, 3]")
        if valid.shape != masks.shape[:2] or valid.shape[1] < 1:
            raise ValueError("event_mask must match events, with at least one padded slot")
        if features.shape != (*valid.shape, self.config.event_feature_dim):
            raise ValueError("event_features has an unexpected shape")
        if metadata.shape != (masks.shape[0], self.config.bar_feature_dim):
            raise ValueError("bar_features has an unexpected shape")
        if hold.shape != (masks.shape[0], 2):
            raise ValueError("bar_hold must have shape [bars, 2]")
        if masks.shape[0] == 0:
            raise ValueError("A chart batch must contain at least one bar")
        # Bars are length-bucketed and cropped within microbatches, so one dense
        # bar does not force all other bars' attention maps to be equally large.
        # Collation guarantees the valid event slots form a prefix.
        lengths = valid.sum(dim=1)
        expected_valid = torch.arange(valid.shape[1], device=valid.device)[None, :] < lengths[:, None]
        if not torch.equal(valid, expected_valid):
            raise ValueError("Valid events must occupy a contiguous prefix")
        order = torch.argsort(lengths)
        outputs = []
        for start in range(0, len(order), self.config.bar_microbatch_size):
            indices = order[start : start + self.config.bar_microbatch_size]
            length = max(1, int(lengths[indices].max().item()))
            arguments = (
                masks[indices, :length], features[indices, :length],
                valid[indices, :length], metadata[indices], hold[indices],
            )
            if self.config.checkpoint_bars and self.training and torch.is_grad_enabled():
                output = checkpoint(
                    self._encode_bar_microbatch, *arguments, use_reentrant=False,
                )
            else:
                output = self._encode_bar_microbatch(*arguments)
            outputs.append(output)
        return torch.cat(outputs, dim=0)[torch.argsort(order)]

    def encode_chart(self, batch: Mapping[str, Any]) -> Tensor:
        if "chart" in batch and "event_masks" not in batch:
            batch = batch["chart"]
        bars = self._encode_bars(batch)
        chart_index = batch["chart_index"].long()
        bar_index = batch["bar_index"].long()
        chart_count = int(batch["chart_count"])
        if chart_index.shape != (len(bars),) or bar_index.shape != (len(bars),):
            raise ValueError("chart_index and bar_index must contain one entry per bar")
        if chart_count < 1 or torch.any(chart_index < 0) or torch.any(chart_index >= chart_count):
            raise ValueError("Invalid chart_index or chart_count")
        counts = torch.bincount(chart_index, minlength=chart_count)
        if torch.any(counts == 0):
            raise ValueError("Each chart must contain at least one bar")
        if torch.any(bar_index < 0) or torch.any(bar_index >= counts[chart_index]):
            raise ValueError("Bar indices must be contiguous within each chart")
        max_bars = int(counts.max().item())
        if torch.unique(chart_index * max_bars + bar_index).numel() != len(bars):
            raise ValueError("Duplicate bar indices within a chart")
        sequence = bars.new_zeros(chart_count, max_bars, self.config.hidden_dim)
        sequence[chart_index, bar_index] = bars
        positions = torch.arange(max_bars, device=bars.device)
        valid = positions.unsqueeze(0) < counts.unsqueeze(1)
        sequence = sequence + _position_features(positions, self.config.hidden_dim)
        sequence = sequence.masked_fill(~valid.unsqueeze(-1), 0)
        encoded = self.chart_encoder(sequence, src_key_padding_mask=~valid)
        pooled = _masked_mean(encoded, valid)
        return F.normalize(self.chart_projection(pooled).float(), dim=-1)

    def encode_audio(self, batch: Mapping[str, Any]) -> Tensor:
        features = batch["audio_features"]
        times = batch["audio_times"]
        valid = batch["audio_mask"].bool()
        if features.ndim != 3 or features.shape[-1] != self.config.audio_feature_dim:
            raise ValueError("audio_features has an unexpected shape")
        if times.shape != features.shape[:2] or valid.shape != times.shape:
            raise ValueError("audio_times and audio_mask must match audio_features")
        if torch.any(valid.sum(dim=1) == 0):
            raise ValueError("Every recording needs at least one valid audio feature")
        features = features.masked_fill(~valid.unsqueeze(-1), 0)
        times = times.masked_fill(~valid, 0)
        sequence = self.audio_input(features) + _position_features(times, self.config.hidden_dim)
        sequence = sequence.masked_fill(~valid.unsqueeze(-1), 0)
        encoded = self.audio_encoder(sequence, src_key_padding_mask=~valid)
        pooled = _masked_mean(encoded, valid)
        return F.normalize(self.audio_projection(pooled).float(), dim=-1)

    def forward(self, batch: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
        return self.encode_audio(batch), self.encode_chart(batch)


def contrastive_loss(
    audio_embeddings: Tensor, chart_embeddings: Tensor,
    logit_scale: Tensor | float, recording_ids: Sequence[str] | None = None,
) -> Tensor:
    """Symmetric CLIP loss for one chart per distinct recording in a batch.

``logit_scale`` is the *logarithm* of inverse temperature, as stored on the
model. Known alternative charts must not be passed as ordinary negatives.
    """
    if audio_embeddings.ndim != 2 or chart_embeddings.shape != audio_embeddings.shape:
        raise ValueError("Paired embeddings must have the same [batch, dimension] shape")
    count = audio_embeddings.shape[0]
    if count == 0:
        raise ValueError("Cannot compute contrastive loss for an empty batch")
    if recording_ids is not None:
        if len(recording_ids) != count:
            raise ValueError("recording_ids must match the batch size")
        if len(set(recording_ids)) != count:
            raise ValueError("Contrastive batches must contain unique recording IDs")
    with torch.autocast(device_type=audio_embeddings.device.type, enabled=False):
        audio = F.normalize(audio_embeddings.float(), dim=-1)
        chart = F.normalize(chart_embeddings.float(), dim=-1)
        scale = torch.as_tensor(logit_scale, device=audio.device, dtype=torch.float32)
        scale = scale.clamp(min=math.log(1e-3), max=math.log(100.0)).exp()
        logits = scale * (audio @ chart.T)
        targets = torch.arange(count, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
