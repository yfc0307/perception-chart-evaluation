"""Lane-layout diagnostics with exactly preserved note and release times.

These interventions do not establish worse music alignment. Whole-chart mirror
is an alignment-preserving control; local changes probe pattern sensitivity.
The original bar-shuffle implementation and its frozen protocol are untouched.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import permutations

import numpy as np

from music_chart.osu import Note, encode_chart
from .bar_shuffle import PreparedChart, notes_hash, prepare_chart, validate_notes


VERSION = "lane_layout_diagnostic_v1"
MODES = ("global_mirror", "bar_mirror", "bar_permutation")
IDENTITY = (0, 1, 2, 3)
MIRROR = (3, 2, 1, 0)
NONIDENTITY_PERMUTATIONS = tuple(p for p in permutations(range(4)) if p != IDENTITY)


def _note_counter(notes, include_lane=True):
    if include_lane:
        return Counter((n.start_ms, n.end_ms, n.lane, n.kind) for n in notes)
    return Counter((n.start_ms, n.end_ms, n.kind) for n in notes)


def _action_cardinality(masks):
    return np.asarray([[int(value).bit_count() for value in row] for row in masks], dtype=np.int64)


def transform_chart(arrays, mode: str, seed: int):
    """Return ``(encoded_chart, audit)`` or ``(None, skipped_audit)``.

    ``global_mirror`` reverses every lane, including all crossing holds. Local
    modes use exactly the eligible indices of the existing bar-shuffle protocol.
    ``bar_mirror`` flips a fair coin independently for each eligible bar;
    ``bar_permutation`` draws uniformly from the 23 nonidentity lane bijections
    independently per eligible bar. All mappings are source-lane -> target-lane.

    No retries are hidden inside this function. Empty, symmetric or unselected
    content can produce a legitimate unchanged outcome, returned explicitly.
    Neither source arrays nor source note objects are modified.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown lane perturbation mode: {mode}")
    prepared = arrays if isinstance(arrays, PreparedChart) else prepare_chart(arrays)
    rng = np.random.default_rng(seed)
    original = prepared.original_arrays
    count = len(prepared.bars)
    eligible = list(range(count)) if mode == "global_mirror" else list(prepared.eligibility["eligible_indices"])
    audit = {
        "version": VERSION, "mode": mode, "seed": int(seed),
        "label": "lane_layout_diagnostic_not_quality_negative",
        "total_bars": count, "eligible_bars": len(eligible),
        "eligible_indices": eligible, "eligible_fraction": len(eligible) / count,
        "eligibility_rule": "whole_chart" if mode == "global_mirror" else "unchanged_bar_shuffle_v1_eligible_indices",
        "selection_probability": 0.5 if mode == "bar_mirror" else 1.0,
        "source_notes_sha256": prepared.source_notes_hash,
    }
    if not eligible:
        return None, {**audit, "status": "skipped", "reason": "no_eligible_local_bar"}

    maps = [IDENTITY for _ in range(count)]
    for index in eligible:
        if mode == "global_mirror":
            maps[index] = MIRROR
        elif mode == "bar_mirror":
            if rng.random() < 0.5:
                maps[index] = MIRROR
        else:
            maps[index] = NONIDENTITY_PERMUTATIONS[int(rng.integers(len(NONIDENTITY_PERMUTATIONS)))]
    selected = [i for i, mapping in enumerate(maps) if mapping != IDENTITY]
    audit.update({
        "selected_bar_count": len(selected), "selected_bar_indices": selected,
        "selected_fraction_of_eligible": len(selected) / len(eligible),
        "destination_lane_for_source_lane": {str(i): list(maps[i]) for i in selected},
    })
    starts = original["bar_bounds_ms"][:, 0]
    positions = np.searchsorted(starts, original["notes"][:, 0], side="right") - 1
    changed_notes = [Note(note.start_ms, note.end_ms, maps[int(index)][note.lane], note.kind)
                     for note, index in zip(prepared.chart.notes, positions)]
    before, after = _note_counter(prepared.chart.notes), _note_counter(changed_notes)
    changed_note_count = len(changed_notes) - sum((before & after).values())
    audit.update({"changed_note_count": changed_note_count,
                  "actual_changed_note_fraction": changed_note_count / len(changed_notes),
                  "notes": len(changed_notes), "holds": sum(n.kind for n in changed_notes)})
    if before == after:
        return None, {**audit, "status": "skipped", "reason": "content_unchanged",
                      "changed_bar_count": 0, "changed_bar_indices": [], "actual_changed_fraction": 0.0}

    validate_notes(changed_notes)
    if _note_counter(prepared.chart.notes, False) != _note_counter(changed_notes, False):
        raise ValueError("Lane-agnostic note timing or kind changed")
    transformed_chart = replace(prepared.chart, notes=changed_notes)
    result = encode_chart(transformed_chart, prepared.bars, prepared.chart.timing_points)
    # No onset, release or positional feature may change in a lane-only test.
    stable = ("event_features", "event_time_ms", "bar_offsets", "bar_features",
              "bar_bounds_ms", "timing_points")
    for key in stable:
        if not np.array_equal(result[key], original[key]):
            raise ValueError(f"Lane-only transformation changed {key}")
    if not np.array_equal(_action_cardinality(result["event_masks"]), _action_cardinality(original["event_masks"])):
        raise ValueError("Onset/release chord cardinalities changed")
    if mode != "global_mirror" and not np.array_equal(result["bar_hold"], original["bar_hold"]):
        raise ValueError("Local lane transformation changed a boundary hold")
    changed_bars = []
    for i in range(count):
        a, b = map(int, original["bar_offsets"][i:i+2])
        if (not np.array_equal(original["event_masks"][a:b], result["event_masks"][a:b])
                or not np.array_equal(original["bar_hold"][i], result["bar_hold"][i])):
            changed_bars.append(i)
    if mode != "global_mirror" and not set(changed_bars) <= set(eligible):
        raise ValueError("Local lane transformation changed an ineligible bar")
    if not changed_bars:
        raise ValueError("Changed note content did not change any chart-bar input")
    audit.update({
        "status": "ok", "changed_bar_count": len(changed_bars),
        "changed_bar_indices": changed_bars,
        "actual_changed_fraction": len(changed_bars) / count,
        "changed_fraction_of_eligible": len(changed_bars) / len(eligible),
        "candidate_notes_sha256": notes_hash(changed_notes),
        "checks": {"note_count_preserved": len(changed_notes) == len(prepared.chart.notes),
                   "lane_agnostic_note_and_release_times_preserved": True,
                   "hold_durations_preserved": True, "chord_cardinalities_preserved": True,
                   "all_timing_features_unchanged": True, "valid_lane_occupancy": True,
                   "transformation_stays_within_declared_scope": True,
                   "nonidentity_content": True},
    })
    return result, audit
