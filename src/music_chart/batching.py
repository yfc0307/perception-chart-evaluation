"""Collation of complete audio/chart pairs; no bars or events are truncated."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


def _tensor(value: Any, dtype: torch.dtype) -> Tensor:
    return torch.as_tensor(value, dtype=dtype)


def collate_pairs(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Make True-valid padded tensors from paired cache records.

Each sample has IDs, audio_features [T,D], audio_times [T], and a ``chart``
dictionary with event_masks [E,3], event_features [E,F], bar_offsets [B+1],
bar_features [B,G], and bar_hold [B,2]. ``bar_ptr`` is accepted as a legacy
alias for bar_offsets. Empty bars are retained, including their hold states.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    audio_features, audio_times = [], []
    bar_masks, bar_events, bar_features, bar_holds = [], [], [], []
    chart_indices, bar_indices = [], []
    audio_dim = event_dim = metadata_dim = None
    for chart_number, sample in enumerate(samples):
        audio = _tensor(sample["audio_features"], torch.float32)
        times = _tensor(sample["audio_times"], torch.float32)
        if audio.ndim != 2 or len(audio) == 0 or times.shape != (len(audio),):
            raise ValueError("Each recording needs [T,D] features and [T] times, with T > 0")
        if audio_dim is None:
            audio_dim = audio.shape[1]
        if audio.shape[1] != audio_dim:
            raise ValueError("All audio features in a batch must have the same dimension")
        if not torch.isfinite(audio).all() or not torch.isfinite(times).all():
            raise ValueError("Audio features and times must be finite")
        audio_features.append(audio)
        audio_times.append(times)
        chart = sample["chart"]
        masks = _tensor(chart["event_masks"], torch.long)
        events = _tensor(chart["event_features"], torch.float32)
        offset_value = chart["bar_offsets"] if "bar_offsets" in chart else chart["bar_ptr"]
        offsets = _tensor(offset_value, torch.long)
        metadata = _tensor(chart["bar_features"], torch.float32)
        holds = _tensor(chart["bar_hold"], torch.long)
        if masks.ndim != 2 or masks.shape[1] != 3:
            raise ValueError("Chart event_masks must have shape [events, 3]")
        if events.ndim != 2 or events.shape[0] != masks.shape[0]:
            raise ValueError("Chart event_features must have one row per event")
        if metadata.ndim != 2 or metadata.shape[0] < 1:
            raise ValueError("Every chart must contain at least one bar")
        count = metadata.shape[0]
        if holds.shape != (count, 2):
            raise ValueError("bar_hold must have shape [bars, 2]")
        if offsets.shape != (count + 1,) or offsets[0] != 0 or offsets[-1] != len(masks):
            raise ValueError("bar_offsets must start at zero and cover every event")
        if torch.any(offsets[1:] < offsets[:-1]):
            raise ValueError("bar_offsets must be nondecreasing")
        if torch.any(masks < 0) or torch.any(masks > 15) or torch.any(holds < 0) or torch.any(holds > 15):
            raise ValueError("Lane and hold bitmasks must be between 0 and 15")
        if not torch.isfinite(events).all() or not torch.isfinite(metadata).all():
            raise ValueError("Chart features must be finite")
        if event_dim is None:
            event_dim, metadata_dim = events.shape[1], metadata.shape[1]
        if events.shape[1] != event_dim or metadata.shape[1] != metadata_dim:
            raise ValueError("Chart feature dimensions must agree across the batch")
        for bar_number in range(count):
            start, end = int(offsets[bar_number]), int(offsets[bar_number + 1])
            bar_masks.append(masks[start:end])
            bar_events.append(events[start:end])
            chart_indices.append(chart_number)
            bar_indices.append(bar_number)
        bar_features.append(metadata)
        bar_holds.append(holds)
    # At least one padded event slot keeps silence-only batches well formed;
    # the bar encoder always supplies the actual valid CLS token.
    max_events = max(1, max(len(value) for value in bar_masks))
    padded_masks = torch.zeros(len(bar_masks), max_events, 3, dtype=torch.long)
    padded_events = torch.zeros(len(bar_events), max_events, event_dim, dtype=torch.float32)
    event_valid = torch.zeros(len(bar_masks), max_events, dtype=torch.bool)
    for row, (masks, events) in enumerate(zip(bar_masks, bar_events)):
        padded_masks[row, : len(masks)] = masks
        padded_events[row, : len(events)] = events
        event_valid[row, : len(events)] = True
    audio_lengths = torch.tensor([len(value) for value in audio_features])
    padded_audio = pad_sequence(audio_features, batch_first=True)
    result = {
        "audio_features": padded_audio,
        "audio_times": pad_sequence(audio_times, batch_first=True),
        "audio_mask": torch.arange(padded_audio.shape[1])[None, :] < audio_lengths[:, None],
        "event_masks": padded_masks,
        "event_features": padded_events,
        "event_mask": event_valid,
        "bar_features": torch.cat(bar_features),
        "bar_hold": torch.cat(bar_holds),
        "chart_index": torch.tensor(chart_indices, dtype=torch.long),
        "bar_index": torch.tensor(bar_indices, dtype=torch.long),
        "chart_count": len(samples),
    }
    for name in ("recording_id", "chart_id", "split_group_id"):
        result[name + "s"] = [sample[name] for sample in samples]
    return result
