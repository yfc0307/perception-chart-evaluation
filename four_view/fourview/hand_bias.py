"""Deterministic left-hand onset concentration with exact timing preservation.

The intervention is a pattern/playability stress test. It is not a human quality
label and does not isolate musical correspondence. Lanes 0 and 1 denote the
left-hand side under the conventional two-keys-per-hand layout.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import groupby, permutations

import numpy as np

from music_chart.osu import Note, encode_chart
from .bar_shuffle import PreparedChart, notes_hash, prepare_chart, validate_notes


VERSION = "left_hand_onset_bias_v1"
MODE = "left_hand_bias"


def hand_statistics(notes):
    """Describe onset allocation and hold duration without judging playability."""
    left = sum(n.lane < 2 for n in notes)
    durations = [max(0.0, n.end_ms - n.start_ms) if n.kind else 0.0 for n in notes]
    total_duration = sum(durations)
    left_duration = sum(d for n, d in zip(notes, durations) if n.lane < 2)
    return {
        "notes": len(notes), "left_onsets": left, "right_onsets": len(notes) - left,
        "left_onset_share": left / len(notes),
        "lane_onsets": [sum(n.lane == lane for n in notes) for lane in range(4)],
        "hold_duration_ms": total_duration, "left_hold_duration_ms": left_duration,
        "left_hold_duration_share": left_duration / total_duration if total_duration else None,
    }


def bias_notes(notes):
    """Return a globally maximum-left-onset assignment and optimization audit.

    Dynamic programming enumerates lane assignments for the active holds at each
    onset group. At most 24 assignments exist for any active-hold set. All taps
    at the same time require distinct free lanes. A hold releases its lane at
    its endpoint, matching the existing chart validator.

    The lexicographic objective minimizes right-hand onset count, changed source
    note lanes and within-hand lane-index changes. The last two terms preserve as
    much source organization as the primary objective permits. Enumeration order
    resolves any remaining ties. No model score or random seed enters the rule.

    This maximizes note-onset share, not hold-duration share. An already optimal
    original is retained exactly because its secondary cost is zero.
    """
    notes = list(notes)
    validate_notes(notes)
    indexed = sorted(enumerate(notes), key=lambda pair: (pair[1].start_ms, pair[0]))
    # States are tuples of (source note index, assigned lane) for active holds.
    # Nodes retain backpointers without copying the complete chart per state.
    nodes = [(None, ())]
    states = {(): ((0, 0, 0), 0)}
    max_states = 1
    group_count = 0
    for time, iterator in groupby(indexed, key=lambda pair: pair[1].start_ms):
        group = list(iterator)
        group_count += 1
        reduced = {}
        for active, value in states.items():
            key = tuple((index, lane) for index, lane in active if notes[index].end_ms > time)
            if key not in reduced or value[0] < reduced[key][0]:
                reduced[key] = value
        candidates = {}
        for active, (cost, previous_node) in reduced.items():
            occupied = {lane for _, lane in active}
            free = [lane for lane in range(4) if lane not in occupied]
            if len(group) > len(free):
                continue
            for lanes in permutations(free, len(group)):
                assignment = tuple((index, lane) for (index, _), lane in zip(group, lanes))
                new_active = tuple(sorted(active + tuple(
                    (index, lane) for (index, note), lane in zip(group, lanes) if note.kind)))
                new_cost = (
                    cost[0] + sum(lane >= 2 for lane in lanes),
                    cost[1] + sum(lane != note.lane for (_, note), lane in zip(group, lanes)),
                    cost[2] + sum(lane % 2 != note.lane % 2 for (_, note), lane in zip(group, lanes)),
                )
                if new_active not in candidates or new_cost < candidates[new_active][0]:
                    candidates[new_active] = (new_cost, previous_node, assignment)
        if not candidates:
            raise ValueError("No collision-free four-lane assignment exists")
        states = {}
        for active, (cost, previous_node, assignment) in candidates.items():
            nodes.append((previous_node, assignment))
            states[active] = (cost, len(nodes) - 1)
        max_states = max(max_states, len(states))
    cost, node = min(states.values(), key=lambda item: item[0])
    lanes = [n.lane for n in notes]
    while node:
        parent, assignment = nodes[node]
        for index, lane in assignment:
            lanes[index] = lane
        node = parent
    result = [Note(n.start_ms, n.end_ms, lane, n.kind) for n, lane in zip(notes, lanes)]
    validate_notes(result)
    return result, {
        "objective": ["minimum_right_hand_onsets", "minimum_changed_source_note_lanes",
                      "minimum_within_hand_lane_index_changes"],
        "objective_values": list(cost), "optimal_right_onsets": int(cost[0]),
        "maximum_left_onsets": len(notes) - int(cost[0]),
        "maximum_active_assignment_states": max_states, "onset_groups": group_count,
        "release_time_lane_reuse": True,
    }


def _cardinalities(masks):
    return np.asarray([[int(value).bit_count() for value in row] for row in masks], dtype=np.int64)


def transform_chart(arrays):
    """Return encoded candidate and audit, retaining unchanged originals as ties."""
    prepared = arrays if isinstance(arrays, PreparedChart) else prepare_chart(arrays)
    original = prepared.original_arrays
    source_notes = prepared.chart.notes
    candidate_notes, optimization = bias_notes(source_notes)
    before = Counter((n.start_ms, n.end_ms, n.lane, n.kind) for n in source_notes)
    after = Counter((n.start_ms, n.end_ms, n.lane, n.kind) for n in candidate_notes)
    source_timing = Counter((n.start_ms, n.end_ms, n.kind) for n in source_notes)
    candidate_timing = Counter((n.start_ms, n.end_ms, n.kind) for n in candidate_notes)
    if source_timing != candidate_timing:
        raise ValueError("Hand bias changed lane-agnostic note timing")
    candidate = encode_chart(replace(prepared.chart, notes=candidate_notes), prepared.bars,
                             prepared.chart.timing_points)
    for key in ("event_features", "event_time_ms", "bar_offsets", "bar_features",
                "bar_bounds_ms", "timing_points"):
        if not np.array_equal(candidate[key], original[key]):
            raise ValueError(f"Hand bias changed {key}")
    if not np.array_equal(_cardinalities(candidate["event_masks"]), _cardinalities(original["event_masks"])):
        raise ValueError("Hand bias changed action chord cardinalities")
    if not np.array_equal(_cardinalities(candidate["bar_hold"]), _cardinalities(original["bar_hold"])):
        raise ValueError("Hand bias changed boundary hold cardinalities")
    changed_bars = []
    for index in range(len(prepared.bars)):
        a, b = map(int, original["bar_offsets"][index:index + 2])
        if (not np.array_equal(candidate["event_masks"][a:b], original["event_masks"][a:b])
                or not np.array_equal(candidate["bar_hold"][index], original["bar_hold"][index])):
            changed_bars.append(index)
    changed_notes = len(source_notes) - sum((before & after).values())
    source_stats, candidate_stats = hand_statistics(source_notes), hand_statistics(candidate_notes)
    gain = candidate_stats["left_onsets"] - source_stats["left_onsets"]
    if gain < 0 or (gain == 0 and changed_notes):
        raise ValueError("Hand bias failed monotonicity or unchanged-optimum rule")
    audit = {
        "version": VERSION, "mode": MODE, "status": "ok" if changed_notes else "unchanged",
        "label": "playability_stress_not_quality_negative", "hand_definition": "left_lanes_0_and_1",
        "scope": "whole_chart_including_boundary_crossing_holds", "seed": None,
        "eligibility_rule": "whole_chart", "total_bars": len(prepared.bars),
        "eligible_bars": len(prepared.bars), "eligible_fraction": 1.0,
        "notes": len(source_notes), "holds": sum(n.kind for n in source_notes),
        "changed_note_count": changed_notes, "actual_changed_note_fraction": changed_notes / len(source_notes),
        "changed_bar_count": len(changed_bars), "changed_bar_indices": changed_bars,
        "actual_changed_fraction": len(changed_bars) / len(prepared.bars),
        "original_left_onset_share": source_stats["left_onset_share"],
        "candidate_left_onset_share": candidate_stats["left_onset_share"],
        "left_onset_share_increase": gain / len(source_notes),
        "original_left_hold_duration_share": source_stats["left_hold_duration_share"],
        "candidate_left_hold_duration_share": candidate_stats["left_hold_duration_share"],
        "source_statistics": source_stats, "candidate_statistics": candidate_stats,
        "optimization": optimization, "source_notes_sha256": prepared.source_notes_hash,
        "candidate_notes_sha256": notes_hash(candidate_notes),
        "checks": {"note_count_preserved": True, "lane_agnostic_note_and_release_times_preserved": True,
                   "hold_durations_preserved": True, "chord_cardinalities_preserved": True,
                   "boundary_hold_cardinalities_preserved": True, "all_timing_features_unchanged": True,
                   "valid_lane_occupancy": True, "left_onsets_nondecreasing": True,
                   "unchanged_if_no_left_onset_gain": True, "global_optimum_dynamic_program": True},
    }
    return candidate, audit
