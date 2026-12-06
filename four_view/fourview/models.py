"""Independent whole-example encoders for acoustic, symbolic and visual views.

The existing two-view A/C encoder is reused without modifying the original
project.  S windows depend only on audio-relative seconds and recording duration;
no music encoder reads chart boundaries.  All masks use True for valid values.
"""
from __future__ import annotations

import math
from dataclasses import fields
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from music_chart.models import (
    ModelConfig, MusicChartModel, _masked_mean, _position_features,
    _projection, _transformer,
)


MUSIC_VIEWS = ("A", "S", "H")
CHART_VIEWS = ("C", "V")


def _chart_sequence(bars: Tensor, batch: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
    chart_index, bar_index = batch["chart_index"].long(), batch["bar_index"].long()
    count = int(batch["chart_count"])
    if chart_index.shape != (len(bars),) or bar_index.shape != (len(bars),):
        raise ValueError("chart_index/bar_index must contain one entry per bar")
    if count < 1 or torch.any(chart_index < 0) or torch.any(chart_index >= count):
        raise ValueError("Invalid chart_index or chart_count")
    counts = torch.bincount(chart_index, minlength=count)
    if torch.any(counts == 0):
        raise ValueError("Every chart must contain at least one bar")
    if torch.any(bar_index < 0) or torch.any(bar_index >= counts[chart_index]):
        raise ValueError("Bar indices must be contiguous within a chart")
    length = int(counts.max().item())
    if torch.unique(chart_index * length + bar_index).numel() != len(bars):
        raise ValueError("Duplicate bar index")
    sequence = bars.new_zeros(count, length, bars.shape[-1])
    sequence[chart_index, bar_index] = bars
    positions = torch.arange(length, device=bars.device)
    valid = positions[None, :] < counts[:, None]
    sequence = sequence + _position_features(positions, bars.shape[-1])
    return sequence.masked_fill(~valid.unsqueeze(-1), 0), valid


class CachedFeatureEncoder(nn.Module):
    """The same trainable aggregation as A, for cached AMT hidden features H."""
    def __init__(self, config: ModelConfig, feature_dim: int):
        super().__init__()
        if feature_dim < 1:
            raise ValueError("hidden_feature_dim must be positive")
        self.config, self.feature_dim = config, feature_dim
        self.input = nn.Sequential(nn.Linear(feature_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim))
        self.encoder = _transformer(config, config.audio_layers)
        self.projection = _projection(config)

    def forward(self, features: Tensor, times: Tensor, valid: Tensor, available: Tensor) -> Tensor:
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise ValueError("hidden_features has an unexpected shape")
        if times.shape != features.shape[:2] or valid.shape != times.shape:
            raise ValueError("hidden_times/mask must match hidden_features")
        if available.shape != (len(features),):
            raise ValueError("hidden_available must have shape [recordings]")
        selected = torch.nonzero(available, as_tuple=False).flatten()
        result = features.new_zeros(len(features), self.config.embedding_dim, dtype=torch.float32)
        if not selected.numel():
            return result
        x, t, mask = features[selected], times[selected], valid[selected].bool()
        if torch.any(mask.sum(1) == 0):
            raise ValueError("An available hidden-feature view needs at least one frame")
        if not torch.isfinite(x[mask]).all() or not torch.isfinite(t[mask]).all():
            raise ValueError("Valid hidden features and timestamps must be finite")
        x, t = x.masked_fill(~mask.unsqueeze(-1), 0), t.masked_fill(~mask, 0)
        x = self.input(x) + _position_features(t, self.config.hidden_dim)
        x = x.masked_fill(~mask.unsqueeze(-1), 0)
        x = self.encoder(x, src_key_padding_mask=~mask)
        result[selected] = F.normalize(self.projection(_masked_mean(x, mask)).float(), dim=-1)
        return result


class VisualChartEncoder(nn.Module):
    """Small CNN retaining four spatial lane bins, followed by the bar sequence."""
    def __init__(self, config: ModelConfig, channels=3, microbatch_size=16):
        super().__init__()
        if channels < 1 or microbatch_size < 1:
            raise ValueError("Image channels and microbatch size must be positive")
        self.config, self.channels, self.microbatch_size = config, channels, microbatch_size
        # GroupNorm (not BatchNorm) makes individual images independent of which
        # other bars share a memory microbatch. Pooling keeps lane/time geometry.
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 4)), nn.Flatten(),
            nn.Linear(64 * 8 * 4, config.hidden_dim), nn.LayerNorm(config.hidden_dim),
        )
        self.metadata = nn.Sequential(nn.Linear(config.bar_feature_dim, config.hidden_dim), nn.GELU())
        self.hold = nn.ModuleList([nn.Embedding(16, config.hidden_dim) for _ in range(2)])
        self.encoder = _transformer(config, config.chart_layers)
        self.projection = _projection(config)

    def forward(self, batch: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
        images = batch["bar_images"]
        if images.ndim != 4 or images.shape[1] != self.channels or images.shape[0] < 1:
            raise ValueError("bar_images must have shape [bars, channels, height, width]")
        if not torch.isfinite(images).all():
            raise ValueError("bar_images must be finite")
        if images.shape[0] != len(batch["bar_features"]):
            raise ValueError("Rendered images and structured bars must correspond exactly")
        rows = []
        for start in range(0, len(images), self.microbatch_size):
            x = images[start:start + self.microbatch_size]
            if self.config.checkpoint_bars and self.training and torch.is_grad_enabled():
                rows.append(checkpoint(self.cnn, x, use_reentrant=False))
            else:
                rows.append(self.cnn(x))
        bars = torch.cat(rows, dim=0) + self.metadata(batch["bar_features"])
        for i, embedding in enumerate(self.hold):
            bars = bars + embedding(batch["bar_hold"][:, i])
        sequence, valid = _chart_sequence(bars, batch)
        encoded = self.encoder(sequence, src_key_padding_mask=~valid)
        return F.normalize(self.projection(_masked_mean(encoded, valid)).float(), dim=-1), bars


class TranscriptionEncoder(nn.Module):
    """Estimated notes -> fixed-duration windows -> complete recording.

score_features contains five values per note: within-window onset (recomputed
here from absolute time), duration seconds, pitch/127, program/128, drum flag.
Successful empty transcriptions are valid views. Failed transcriptions are not.
"""
    def __init__(self, config: ModelConfig, window_seconds=5.0, window_layers=2,
                 score_layers=4, microbatch_size=16):
        super().__init__()
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("score_window_seconds must be positive and finite")
        if min(window_layers, score_layers, microbatch_size) < 1:
            raise ValueError("Score layers and microbatch size must be positive")
        self.config = config
        self.window_seconds, self.microbatch_size = float(window_seconds), int(microbatch_size)
        width = config.hidden_dim
        self.input = nn.Sequential(nn.Linear(5, width), nn.GELU(), nn.Linear(width, width))
        self.window_metadata = nn.Sequential(nn.Linear(1, width), nn.GELU())
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.cls, std=0.02)
        self.window_encoder = _transformer(config, int(window_layers))
        self.song_encoder = _transformer(config, int(score_layers))
        self.projection = _projection(config)

    def _encode_windows(self, features: Tensor, valid: Tensor, duration: Tensor) -> Tensor:
        features = features.masked_fill(~valid.unsqueeze(-1), 0)
        events = self.input(features)
        # Relative timestamp is already a numeric feature. Event-order features
        # distinguish sequential tokens without requiring beat or bar estimates.
        events = events + _position_features(torch.arange(events.shape[1], device=events.device), self.config.hidden_dim)
        cls = self.cls.expand(len(features), -1, -1) + self.window_metadata(duration[:, None]).unsqueeze(1)
        sequence = torch.cat([cls, events], dim=1)
        valid = torch.cat([torch.ones(len(valid), 1, dtype=torch.bool, device=valid.device), valid], dim=1)
        return self.window_encoder(sequence, src_key_padding_mask=~valid)[:, 0]

    def forward(self, batch: Mapping[str, Any]) -> Tensor:
        features, times = batch["score_features"], batch["score_times"]
        mask, available = batch["score_mask"].bool(), batch["score_available"].bool()
        durations = batch["score_durations"]
        if features.ndim != 3 or features.shape[-1] != 5 or times.shape != features.shape[:2] or mask.shape != times.shape:
            raise ValueError("score_features/times/mask shapes disagree")
        count = len(features)
        if durations.shape != (count,) or available.shape != (count,):
            raise ValueError("score_durations/available must contain one value per recording")
        result = features.new_zeros(count, self.config.embedding_dim, dtype=torch.float32)
        selected = torch.nonzero(available, as_tuple=False).flatten()
        if not selected.numel():
            return result
        if not torch.isfinite(durations[selected]).all() or torch.any(durations[selected] <= 0):
            raise ValueError("Available transcriptions need positive full-recording durations")
        windows, window_lengths, window_durations, owner, position, centers = [], [], [], [], [], []
        counts = []
        for local, original in enumerate(selected.tolist()):
            duration = float(durations[original].item())
            x, t = features[original, mask[original]], times[original, mask[original]]
            if not torch.isfinite(x).all() or not torch.isfinite(t).all():
                raise ValueError("Valid transcription notes must be finite")
            if torch.any(t < 0) or torch.any(t >= duration):
                raise ValueError("Transcription onsets must be within full-recording duration")
            if len(t) > 1 and torch.any(t[1:] < t[:-1]):
                raise ValueError("Transcription notes must be sorted by absolute onset")
            n_windows = max(1, math.ceil(duration / self.window_seconds))
            counts.append(n_windows)
            assignments = torch.floor(t / self.window_seconds).long()
            for number in range(n_windows):
                start = number * self.window_seconds
                end = min(duration, start + self.window_seconds)
                keep = assignments == number
                notes = x[keep].clone()
                if len(notes):
                    notes[:, 0] = (t[keep] - start) / self.window_seconds
                windows.append(notes)
                window_lengths.append(len(notes))
                window_durations.append(end - start)
                owner.append(local)
                position.append(number)
                centers.append((start + end) / 2)
        order = sorted(range(len(windows)), key=lambda i: window_lengths[i])
        outputs = []
        for start in range(0, len(order), self.microbatch_size):
            indices = order[start:start + self.microbatch_size]
            length = max(1, max(window_lengths[i] for i in indices))
            values = features.new_zeros(len(indices), length, 5)
            valid = torch.zeros(len(indices), length, dtype=torch.bool, device=features.device)
            for row, index in enumerate(indices):
                values[row, :window_lengths[index]] = windows[index]
                valid[row, :window_lengths[index]] = True
            d = features.new_tensor([window_durations[i] for i in indices])
            args = (values, valid, d)
            if self.config.checkpoint_bars and self.training and torch.is_grad_enabled():
                outputs.append(checkpoint(self._encode_windows, *args, use_reentrant=False))
            else:
                outputs.append(self._encode_windows(*args))
        inverse = torch.argsort(torch.tensor(order, device=features.device))
        encoded_windows = torch.cat(outputs, dim=0)[inverse]
        sequence = features.new_zeros(len(selected), max(counts), self.config.hidden_dim)
        valid = torch.zeros(len(selected), max(counts), dtype=torch.bool, device=features.device)
        owner_index = torch.tensor(owner, device=features.device)
        position_index = torch.tensor(position, device=features.device)
        sequence[owner_index, position_index] = encoded_windows + _position_features(features.new_tensor(centers), self.config.hidden_dim)
        valid[owner_index, position_index] = True
        encoded = self.song_encoder(sequence, src_key_padding_mask=~valid)
        result[selected] = F.normalize(self.projection(_masked_mean(encoded, valid)).float(), dim=-1)
        return result


class FourViewModel(nn.Module):
    """Configurable A/C/V/S framework and frozen-hidden-feature H controls."""
    EXTRA_KEYS = {
        "views", "score_window_seconds", "score_window_layers", "window_layers", "score_layers",
        "score_microbatch_size", "image_channels", "visual_microbatch_size", "hidden_feature_dim",
        "structure_enabled", "structure_dim",
    }

    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        config = dict(config)
        base_keys = {field.name for field in fields(ModelConfig)}
        unknown = set(config) - base_keys - self.EXTRA_KEYS
        if unknown:
            raise ValueError(f"Unknown model configuration keys: {sorted(unknown)}")
        self.config = config
        self.base_config = ModelConfig(**{k: v for k, v in config.items() if k in base_keys})
        self.views = tuple(config.get("views", ["A", "C", "V", "S"]))
        if not self.views or len(set(self.views)) != len(self.views) or set(self.views) - set(MUSIC_VIEWS + CHART_VIEWS):
            raise ValueError("views must contain distinct supported names A,C,V,S,H")
        if not set(self.views).intersection(MUSIC_VIEWS) or not set(self.views).intersection(CHART_VIEWS):
            raise ValueError("At least one music view and one chart view are required")
        self.base = MusicChartModel(self.base_config)
        # Keep the original module intact while excluding unused towers from the
        # optimizer/parameter count in configurations such as H+C or S+V.
        for name, parameter in self.base.named_parameters():
            if name == "logit_scale":
                continue
            belongs_to_audio = name.startswith(("audio_input.", "audio_encoder.", "audio_projection."))
            if (belongs_to_audio and "A" not in self.views) or (not belongs_to_audio and "C" not in self.views):
                parameter.requires_grad_(False)
        if "V" in self.views:
            self.visual = VisualChartEncoder(self.base_config, int(config.get("image_channels", 3)), int(config.get("visual_microbatch_size", 16)))
        if "S" in self.views:
            self.score = TranscriptionEncoder(
                self.base_config, float(config.get("score_window_seconds", 5.0)),
                int(config.get("score_window_layers", config.get("window_layers", 2))),
                int(config.get("score_layers", self.base_config.audio_layers)),
                int(config.get("score_microbatch_size", 16)),
            )
        if "H" in self.views:
            self.hidden = CachedFeatureEncoder(self.base_config, int(config.get("hidden_feature_dim", 1024)))
        self.structure_enabled = bool(config.get("structure_enabled", False))
        if self.structure_enabled:
            if not {"C", "V"}.issubset(self.views):
                raise ValueError("structure_enabled requires both C and V")
            width = self.base_config.hidden_dim
            dimension = int(config.get("structure_dim", width))
            if dimension < 1:
                raise ValueError("structure_dim must be positive")
            self.structure_chart = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, dimension))
            self.structure_visual = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, dimension))

    @property
    def logit_scale(self):
        return self.base.logit_scale

    def encode_music(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        result = {}
        if "A" in self.views:
            result["A"] = self.base.encode_audio(batch)
        if "S" in self.views:
            result["S"] = self.score(batch)
        if "H" in self.views:
            result["H"] = self.hidden(batch["hidden_features"], batch["hidden_times"], batch["hidden_mask"], batch["hidden_available"].bool())
        return result

    def _encode_charts(self, batch: Mapping[str, Any]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        result, local = {}, {}
        if "C" in self.views:
            bars = self.base._encode_bars(batch)
            sequence, valid = _chart_sequence(bars, batch)
            encoded = self.base.chart_encoder(sequence, src_key_padding_mask=~valid)
            result["C"] = F.normalize(self.base.chart_projection(_masked_mean(encoded, valid)).float(), dim=-1)
            local["chart_bars"] = bars
        if "V" in self.views:
            result["V"], local["visual_bars"] = self.visual(batch)
        return result, local

    def encode_chart(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        return self._encode_charts(batch)[0]

    def forward(self, batch: Mapping[str, Any], return_bars: bool = False) -> dict[str, Any]:
        embeddings = self.encode_music(batch)
        charts, local = self._encode_charts(batch)
        embeddings.update(charts)
        available = {}
        for key, values in embeddings.items():
            if key == "S":
                available[key] = batch["score_available"].bool()
            elif key == "H":
                available[key] = batch["hidden_available"].bool()
            else:
                available[key] = torch.ones(len(values), dtype=torch.bool, device=values.device)
        result = {"embeddings": embeddings, "available": available}
        if return_bars:
            result.update(local)
        if self.structure_enabled:
            result["structure_pairs"] = (self.structure_chart(local["chart_bars"]), self.structure_visual(local["visual_bars"]))
        return result
