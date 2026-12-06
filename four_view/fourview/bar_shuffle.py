"""Deterministic, structurally valid bar rearrangements of cached native 4K charts.

This is a synthetic temporal-disruption intervention, not a human quality label.
No source arrays are edited. Complete internal bars move only within their
original timing section; boundary-crossing holds and timing resets stay fixed.
All model features are rebuilt from the relocated notes and destination grid.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from music_chart.osu import Bar, Chart, Note, TimingPoint, encode_chart, make_bars


VERSION = "safe_internal_bar_shuffle_v1"
TIME_ATOL_MS = 1e-7


def _canonical_notes(notes):
    return sorted((float(n.start_ms), float(n.end_ms), int(n.lane), int(n.kind)) for n in notes)


def notes_hash(notes):
    return hashlib.sha256(json.dumps(_canonical_notes(notes), separators=(",", ":")).encode()).hexdigest()


def validate_notes(notes):
    """Reject malformed events, duplicate lane onsets and hold occupancy conflicts."""
    if not notes:
        raise ValueError("A chart must contain notes")
    lane_start, lane_end = [-math.inf] * 4, [-math.inf] * 4
    for note in sorted(notes, key=lambda n: n.start_ms):
        if note.lane not in range(4) or note.kind not in (0, 1):
            raise ValueError("Invalid lane or note kind")
        if not np.isfinite([note.start_ms, note.end_ms]).all():
            raise ValueError("Nonfinite note timestamp")
        if note.kind and note.end_ms <= note.start_ms:
            raise ValueError("Hold duration must be positive")
        if not note.kind and note.end_ms != -1:
            raise ValueError("Tap end sentinel must be -1")
        if note.start_ms == lane_start[note.lane]:
            raise ValueError("Duplicate same-lane onset")
        if note.start_ms < lane_end[note.lane]:
            raise ValueError("Same-lane hold occupancy conflict")
        lane_start[note.lane] = note.start_ms
        lane_end[note.lane] = note.end_ms if note.kind else note.start_ms


def _bar_signature(notes, start):
    # Only the equality diagnostic is rounded (one nanosecond); moved timestamps
    # are never rounded, quantized, clipped or snapped. This ignores subtraction
    # noise when equivalent patterns lie on an irrational/fractional beat grid.
    return tuple(sorted((round(n.start_ms - start, 6),
                         round(n.end_ms - n.start_ms, 6) if n.kind else -1,
                         n.lane, n.kind) for n in notes))


@dataclass
class PreparedChart:
    original_arrays: dict[str, np.ndarray]
    chart: Chart
    bars: list[Bar]
    bar_notes: list[list[Note]]
    groups: list[list[int]]
    eligibility: dict
    signatures: list[tuple]
    source_notes_hash: str


def prepare_chart(arrays: Mapping[str, np.ndarray]) -> PreparedChart:
    """Restore cached notes/grid and require exact identity re-encoding.

    ``original_arrays`` is freshly reconstructed through the same encoding path
    as every negative. A mismatch raises rather than hiding preprocessing drift.
    """
    required = {"notes", "timing_points", "bar_bounds_ms", "bar_features", "bar_hold",
                "event_masks", "event_features", "event_time_ms", "bar_offsets"}
    if not required <= arrays.keys():
        raise ValueError(f"Missing chart arrays: {sorted(required - arrays.keys())}")
    raw = np.asarray(arrays["notes"])
    timing_array = np.asarray(arrays["timing_points"])
    if raw.ndim != 2 or raw.shape[1] != 4 or timing_array.ndim != 2 or timing_array.shape[1] != 4:
        raise ValueError("Malformed note/timing arrays")
    if not np.isfinite(raw).all() or not np.isfinite(timing_array).all():
        raise ValueError("Nonfinite note/timing arrays")
    if np.any(raw[:, 2:] != np.rint(raw[:, 2:])):
        raise ValueError("Lane and kind must be integers")
    notes = [Note(float(a), float(b), int(c), int(d)) for a, b, c, d in raw]
    validate_notes(notes)
    timing = [TimingPoint(float(a), float(b), int(c), bool(d)) for a, b, c, d in timing_array]
    if (not timing or any(t.beat_length_ms <= 0 or t.meter <= 0 for t in timing)
            or any(a.time_ms >= b.time_ms for a, b in zip(timing, timing[1:]))):
        raise ValueError("Invalid timing grid")
    chart = Chart(Path("synthetic_bar_shuffle.osu"), "unchanged_audio", {}, notes, timing, 14)
    bars = make_bars(timing, min(n.start_ms for n in notes), chart.last_event_ms)
    original = encode_chart(chart, bars, timing)
    mismatched = [key for key in sorted(required)
                  if not np.array_equal(original[key], np.asarray(arrays[key]))]
    if mismatched:
        raise ValueError(f"Identity re-encoding differs from cached arrays: {mismatched}")
    starts = np.array([b.start_ms for b in bars])
    assignments = np.searchsorted(starts, raw[:, 0], side="right") - 1
    bar_notes = [[] for _ in bars]
    for index, note in zip(assignments, notes):
        bar_notes[int(index)].append(note)
    timing_starts = np.asarray([t.time_ms for t in timing])
    reset_times = timing_starts[1:]
    reasons = {}
    grouped = {}
    for i, bar in enumerate(bars):
        reason = []
        if i in (0, len(bars) - 1):
            reason.append("first_or_last_bar")
        if bar.partial:
            reason.append("partial_bar")
        if (np.any(np.isclose(reset_times, bar.start_ms, atol=TIME_ATOL_MS, rtol=0))
                or np.any(np.isclose(reset_times, bar.end_ms, atol=TIME_ATOL_MS, rtol=0))):
            reason.append("adjacent_timing_reset")
        if np.any(original["bar_hold"][i]):
            reason.append("hold_crosses_boundary_including_boundary_release")
        if reason:
            reasons[str(i)] = reason
            continue
        section = max(0, int(np.searchsorted(timing_starts, bar.start_ms, side="right") - 1))
        key = (section, bar.meter, round(bar.beat_length_ms, 6), round(bar.end_ms - bar.start_ms, 6))
        grouped.setdefault(key, []).append(i)
    groups = []
    for group in grouped.values():
        if len(group) >= 2:
            groups.append(group)
        else:
            reasons[str(group[0])] = ["no_compatible_partner"]
    eligible = sorted(i for group in groups for i in group)
    counts = Counter(reason for values in reasons.values() for reason in values)
    eligibility = {
        "total_bars": len(bars), "eligible_bars": len(eligible), "eligible_indices": eligible,
        "eligible_fraction": len(eligible) / len(bars), "compatible_group_sizes": [len(g) for g in groups],
        "excluded_bars": len(reasons), "exclusion_reason_counts": dict(sorted(counts.items())),
        "excluded_indices_with_reasons": reasons, "identity_reencoding_exact": True,
    }
    signatures = [_bar_signature(value, bar.start_ms) for value, bar in zip(bar_notes, bars)]
    return PreparedChart(original, chart, bars, bar_notes, groups, eligibility, signatures, notes_hash(notes))


def shuffle_chart(arrays_or_prepared, fraction: float, seed: int, *, max_attempts: int = 32):
    """Return ``(rebuilt_arrays, audit)`` or ``(None, skipped_audit)``.

    Each compatible group selects ceil(fraction*n) bars, at least two, and uses
    a uniformly sampled Sattolo cycle. Actual movement is explicitly reported:
    small groups and repeated/empty patterns can differ from requested strength.
    No model output enters sampling or validity checks.
    """
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    prepared = arrays_or_prepared if isinstance(arrays_or_prepared, PreparedChart) else prepare_chart(arrays_or_prepared)
    audit = {"version": VERSION, "seed": int(seed), "requested_fraction": float(fraction),
             "eligibility": prepared.eligibility, "source_notes_sha256": prepared.source_notes_hash,
             **{key: prepared.eligibility[key] for key in ("eligible_bars", "total_bars", "eligible_fraction")}}
    if not prepared.groups:
        return None, {**audit, "status": "skipped", "reason": "no_compatible_bar_group", "attempts": 0}
    rng = np.random.default_rng(seed)
    last_reason = "content_identical_permutation"
    for attempt in range(1, max_attempts + 1):
        permutation = np.arange(len(prepared.bars))
        selected = []
        for group in prepared.groups:
            count = min(len(group), max(2, int(math.ceil(fraction * len(group)))))
            destinations = np.sort(rng.choice(group, size=count, replace=False))
            sources = destinations.copy()
            for k in range(count - 1, 0, -1):
                swap = int(rng.integers(0, k))
                sources[k], sources[swap] = sources[swap], sources[k]
            permutation[destinations] = sources
            selected.extend(destinations.tolist())
        changed = [i for i, source in enumerate(permutation)
                   if prepared.signatures[i] != prepared.signatures[int(source)]]
        if not changed:
            continue
        relocated = []
        for destination, source_value in enumerate(permutation):
            source = int(source_value)
            if source == destination:
                relocated.extend(prepared.bar_notes[source])
                continue
            offset = prepared.bars[destination].start_ms - prepared.bars[source].start_ms
            for note in prepared.bar_notes[source]:
                relocated.append(Note(note.start_ms + offset, note.end_ms + offset if note.kind else -1.0,
                                      note.lane, note.kind))
        relocated.sort(key=lambda n: n.start_ms)
        try:
            validate_notes(relocated)
            chart = Chart(prepared.chart.path, prepared.chart.audio_filename, {}, relocated,
                          prepared.chart.timing_points, 14)
            result = encode_chart(chart, prepared.bars, prepared.chart.timing_points)
            if not np.array_equal(result["bar_bounds_ms"], prepared.original_arrays["bar_bounds_ms"]):
                raise ValueError("Bar span changed")
            if not np.array_equal(result["bar_features"], prepared.original_arrays["bar_features"]):
                raise ValueError("Destination grid metadata changed")
            if not np.array_equal(result["bar_hold"], prepared.original_arrays["bar_hold"]):
                raise ValueError("Boundary hold states changed")
            if not np.array_equal(result["timing_points"], prepared.original_arrays["timing_points"]):
                raise ValueError("Timing map changed")
            starts = result["bar_bounds_ms"][:, 0]
            assignment = np.searchsorted(starts, result["notes"][:, 0], side="right") - 1
            rebuilt_groups = [[] for _ in prepared.bars]
            for index, note in zip(assignment, relocated):
                rebuilt_groups[int(index)].append(note)
            rebuilt_signatures = [_bar_signature(notes, bar.start_ms)
                                  for notes, bar in zip(rebuilt_groups, prepared.bars)]
            expected = [prepared.signatures[int(source)] for source in permutation]
            if rebuilt_signatures != expected:
                raise ValueError("Within-bar content changed after relocation")
            if len(relocated) != len(prepared.chart.notes):
                raise ValueError("Note count changed")
        except ValueError as exc:
            last_reason = f"invalid_relocation: {exc}"
            continue
        eligible = prepared.eligibility["eligible_bars"]
        details = {
            "status": "ok", "attempts": attempt, "destination_to_source": permutation.tolist(),
            "selected_bar_count": len(selected), "changed_bar_count": len(changed),
            "changed_bar_indices": changed, "selected_fraction_of_eligible": len(selected) / eligible,
            "changed_fraction_of_eligible": len(changed) / eligible,
            "changed_fraction_of_total": len(changed) / len(prepared.bars),
            "actual_changed_fraction": len(changed) / len(prepared.bars),
            "candidate_notes_sha256": notes_hash(relocated), "notes": len(relocated),
            "holds": sum(n.kind for n in relocated),
            "checks": {"note_count_preserved": True, "within_bar_content_preserved": True,
                       "timing_and_destination_metadata_preserved": True, "bar_span_preserved": True,
                       "boundary_hold_states_preserved": True, "valid_lane_occupancy": True,
                       "nonidentity_content": True},
        }
        return result, {**audit, **details}
    return None, {**audit, "status": "skipped", "reason": last_reason, "attempts": max_attempts}
