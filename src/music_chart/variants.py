"""Controlled whole-song retrieval alternatives to the hierarchical model.

``pooled`` retains the original bar-local encoder but removes both global
sequence encoders and all explicit global location features. ``flat`` processes
one chronological stream of boundary/event tokens, preserving silent bars and
all chart inputs without creating intermediate learned bar representations.
The default factory path constructs the original model without modification.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from .models import (
    ModelConfig, MusicChartModel, _masked_mean, _position_features,
    _projection, _transformer,
)


def _chart_inputs(model: nn.Module, config: ModelConfig, *, bar_input_dim: int | None = None) -> None:
    """Install only chart input modules used by both alternatives."""
    width = config.hidden_dim
    model.event_mask_embeddings = nn.ModuleList([nn.Embedding(16, width) for _ in range(3)])
    model.hold_embeddings = nn.ModuleList([nn.Embedding(16, width) for _ in range(2)])
    model.event_features = nn.Sequential(
        nn.Linear(config.event_feature_dim, width), nn.GELU(), nn.Linear(width, width),
    )
    model.bar_features = nn.Sequential(
        nn.Linear(config.bar_feature_dim if bar_input_dim is None else bar_input_dim, width),
        nn.GELU(), nn.Linear(width, width),
    )
    model.event_norm = nn.LayerNorm(width)


def _output_modules(model: nn.Module, config: ModelConfig) -> None:
    model.chart_projection = _projection(config)
    model.audio_input = nn.Sequential(
        nn.Linear(config.audio_feature_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim),
    )
    model.audio_projection = _projection(config)
    model.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))


def _chart_layout(batch: Mapping[str, Any], bars: int) -> tuple[Tensor, Tensor, int, Tensor]:
    chart_index, bar_index = batch["chart_index"].long(), batch["bar_index"].long()
    count = int(batch["chart_count"])
    if chart_index.shape != (bars,) or bar_index.shape != (bars,):
        raise ValueError("chart_index and bar_index must contain one entry per bar")
    if count < 1 or torch.any(chart_index < 0) or torch.any(chart_index >= count):
        raise ValueError("Invalid chart_index or chart_count")
    counts = torch.bincount(chart_index, minlength=count)
    if torch.any(counts == 0):
        raise ValueError("Each chart must contain at least one bar")
    if torch.any(bar_index < 0) or torch.any(bar_index >= counts[chart_index]):
        raise ValueError("Bar indices must be contiguous within each chart")
    width = int(counts.max().item())
    if torch.unique(chart_index * width + bar_index).numel() != bars:
        raise ValueError("Duplicate bar indices within a chart")
    return chart_index, bar_index, count, counts


class PooledMusicChartModel(MusicChartModel):
    """Mean-pool unordered global audio tokens and locally encoded chart bars.

Bar features 6/7 (progress and relative global time) are discarded. Audio time
values and bar indices are never embedded. Within-bar event order/timing remains.
"""

    def __init__(self, config: ModelConfig) -> None:
        nn.Module.__init__(self)
        if config.bar_feature_dim != 8:
            raise ValueError("Pooled variant requires the documented eight bar features")
        self.config = config
        _chart_inputs(self, config, bar_input_dim=6)
        self.bar_cls = nn.Parameter(torch.empty(1, 1, config.hidden_dim))
        nn.init.normal_(self.bar_cls, std=0.02)
        self.bar_encoder = _transformer(config, config.bar_layers)
        _output_modules(self, config)

    def _encode_bar_microbatch(self, masks: Tensor, features: Tensor, valid: Tensor,
                              bar_features: Tensor, hold: Tensor) -> Tensor:
        return super()._encode_bar_microbatch(masks, features, valid, bar_features[:, :6], hold)

    def encode_chart(self, batch: Mapping[str, Any]) -> Tensor:
        if "chart" in batch and "event_masks" not in batch:
            batch = batch["chart"]
        bars = self._encode_bars(batch)
        owners, _, count, counts = _chart_layout(batch, len(bars))
        summed = bars.new_zeros(count, self.config.hidden_dim).index_add(0, owners, bars)
        pooled = summed / counts[:, None].to(summed.dtype)
        return F.normalize(self.chart_projection(pooled).float(), dim=-1)

    def encode_audio(self, batch: Mapping[str, Any]) -> Tensor:
        features, valid = batch["audio_features"], batch["audio_mask"].bool()
        if features.ndim != 3 or features.shape[-1] != self.config.audio_feature_dim:
            raise ValueError("audio_features has an unexpected shape")
        if valid.shape != features.shape[:2] or torch.any(valid.sum(dim=1) == 0):
            raise ValueError("Every recording needs a matching, nonempty audio mask")
        features = features.masked_fill(~valid.unsqueeze(-1), 0)
        pooled = _masked_mean(self.audio_input(features), valid)
        return F.normalize(self.audio_projection(pooled).float(), dim=-1)


class FlatMusicChartModel(MusicChartModel):
    """One global Transformer over [BAR, events..., BAR, events...] tokens.

Boundary tokens carry existing bar features and incoming/outgoing hold masks;
they also retain empty bars. Event tokens carry the original lane masks and
timing features. Sinusoidal positions refer to the complete token stream.
There is no local bar encoder or learned intermediate bar-level representation.
"""

    def __init__(self, config: ModelConfig, *, flat_layers: int,
                 flat_microbatch_size: int = 2, checkpoint_flat: bool = True) -> None:
        nn.Module.__init__(self)
        if flat_layers < 1 or flat_microbatch_size < 1:
            raise ValueError("flat_layers and flat_microbatch_size must be positive")
        self.config = config
        self.flat_layers = flat_layers
        self.flat_microbatch_size = flat_microbatch_size
        self.checkpoint_flat = checkpoint_flat
        _chart_inputs(self, config)
        self.bar_token = nn.Parameter(torch.empty(config.hidden_dim))
        nn.init.normal_(self.bar_token, std=0.02)
        self.flat_encoder = _transformer(config, flat_layers)
        _output_modules(self, config)
        self.audio_encoder = _transformer(config, config.audio_layers)

    def _flat_chart_inputs(self, batch: Mapping[str, Any]) -> list[tuple[Tensor, ...]]:
        """Return complete raw streams; selection happens before token embedding."""
        masks, features, valid = batch["event_masks"], batch["event_features"], batch["event_mask"].bool()
        metadata, holds = batch["bar_features"], batch["bar_hold"]
        if masks.ndim != 3 or masks.shape[-1] != 3:
            raise ValueError("event_masks must have shape [bars, events, 3]")
        if valid.shape != masks.shape[:2] or valid.shape[1] < 1:
            raise ValueError("event_mask must match events, with at least one padded slot")
        if features.shape != (*valid.shape, self.config.event_feature_dim):
            raise ValueError("event_features has an unexpected shape")
        if metadata.shape != (masks.shape[0], self.config.bar_feature_dim) or holds.shape != (masks.shape[0], 2):
            raise ValueError("bar_features or bar_hold has an unexpected shape")
        owners, bar_indices, count, counts = _chart_layout(batch, len(masks))
        lengths = valid.sum(dim=1)
        expected = torch.arange(valid.shape[1], device=valid.device)[None, :] < lengths[:, None]
        if not torch.equal(valid, expected):
            raise ValueError("Valid events must occupy a contiguous prefix")
        order = torch.argsort(owners * counts.max() + bar_indices)
        # Insert a boundary token before every bar, then discard only padding.
        token_valid = torch.cat((torch.ones_like(valid[:, :1]), valid), dim=1)
        boundary = torch.zeros_like(token_valid)
        boundary[:, 0] = True
        raw_masks = torch.cat((torch.zeros_like(masks[:, :1]), masks), dim=1)
        raw_features = torch.cat((torch.zeros_like(features[:, :1]), features), dim=1)
        raw_metadata = metadata.new_zeros(*token_valid.shape, self.config.bar_feature_dim)
        raw_metadata[:, 0] = metadata
        raw_holds = holds.new_zeros(*token_valid.shape, 2)
        raw_holds[:, 0] = holds
        selected = token_valid[order].reshape(-1)
        token_owners = owners[order, None].expand_as(token_valid).reshape(-1)[selected]
        values = [value[order].reshape(-1, *value.shape[2:])[selected]
                  for value in (raw_masks, raw_features, raw_metadata, raw_holds, boundary)]
        return [tuple(value[token_owners == index] for value in values) for index in range(count)]

    def _encode_flat_microbatch(self, masks: Tensor, features: Tensor, metadata: Tensor,
                               holds: Tensor, boundary: Tensor, valid: Tensor) -> Tensor:
        events = valid & ~boundary
        boundaries = valid & boundary
        sequence = self.bar_token.new_zeros(*valid.shape, self.config.hidden_dim)
        embedded = self.event_features(features[events])
        for field, embedding in enumerate(self.event_mask_embeddings):
            embedded = embedded + embedding(masks[events][:, field])
        sequence[events] = embedded.to(sequence.dtype)
        context = self.bar_features(metadata[boundaries]) + self.bar_token
        for field, embedding in enumerate(self.hold_embeddings):
            context = context + embedding(holds[boundaries][:, field])
        sequence[boundaries] = context.to(sequence.dtype)
        positions = torch.arange(sequence.shape[1], device=sequence.device)
        sequence = self.event_norm(sequence + _position_features(positions, self.config.hidden_dim))
        sequence = sequence.masked_fill(~valid.unsqueeze(-1), 0)
        for layer in self.flat_encoder.layers:
            if self.checkpoint_flat and self.training and torch.is_grad_enabled():
                sequence = checkpoint(layer, sequence, src_key_padding_mask=~valid, use_reentrant=False)
            else:
                sequence = layer(sequence, src_key_padding_mask=~valid)
        sequence = self.flat_encoder.norm(sequence)
        return _masked_mean(sequence, valid)

    def encode_chart(self, batch: Mapping[str, Any]) -> Tensor:
        if "chart" in batch and "event_masks" not in batch:
            batch = batch["chart"]
        charts = self._flat_chart_inputs(batch)
        order = sorted(range(len(charts)), key=lambda index: len(charts[index][0]))
        pooled = []
        for start in range(0, len(order), self.flat_microbatch_size):
            indices = order[start:start + self.flat_microbatch_size]
            lengths = torch.tensor([len(charts[index][0]) for index in indices], device=charts[0][0].device)
            arguments = [pad_sequence([charts[index][field] for index in indices], batch_first=True)
                         for field in range(5)]
            valid = torch.arange(arguments[0].shape[1], device=lengths.device)[None, :] < lengths[:, None]
            pooled.append(self._encode_flat_microbatch(*arguments, valid))
        restore = torch.argsort(torch.tensor(order, device=pooled[0].device))
        values = torch.cat(pooled)[restore]
        return F.normalize(self.chart_projection(values).float(), dim=-1)


def build_model(config: ModelConfig | Mapping[str, Any]) -> MusicChartModel:
    """Construct a named variant while preserving old checkpoint compatibility."""
    if isinstance(config, ModelConfig):
        return MusicChartModel(config)
    values = dict(config)
    architecture = values.pop("architecture", "hierarchical")
    flat_layers = values.pop("flat_layers", None)
    flat_microbatch_size = values.pop("flat_microbatch_size", 2)
    checkpoint_flat = values.pop("checkpoint_flat", True)
    shared = ModelConfig(**values)
    if architecture == "hierarchical":
        return MusicChartModel(shared)
    if architecture == "pooled":
        return PooledMusicChartModel(shared)
    if architecture == "flat":
        return FlatMusicChartModel(shared,
                                  flat_layers=flat_layers if flat_layers is not None else shared.bar_layers + shared.chart_layers,
                                  flat_microbatch_size=flat_microbatch_size,
                                  checkpoint_flat=checkpoint_flat)
    raise ValueError(f"Unknown model architecture: {architecture}")
