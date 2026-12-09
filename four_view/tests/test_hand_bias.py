from itertools import product
from pathlib import Path

import numpy as np
import pytest

from music_chart.osu import Chart, Note, TimingPoint, encode_chart, make_bars
from fourview.bar_shuffle import prepare_chart, validate_notes
from fourview.hand_bias import bias_notes, transform_chart
from fourview.render import render_chart


def encoded(notes, timing=None):
    timing = timing or [TimingPoint(0, 500, 4)]
    notes = sorted(notes, key=lambda n: n.start_ms)
    chart = Chart(Path("unused.osu"), "unused.ogg", {}, notes, timing, 14)
    bars = make_bars(timing, min(n.start_ms for n in notes), chart.last_event_ms)
    return encode_chart(chart, bars, timing)


def brute_force_cost(notes):
    """Independent tiny-chart exhaustive oracle over all four-lane assignments."""
    feasible = []
    for lanes in product(range(4), repeat=len(notes)):
        candidate = [Note(n.start_ms, n.end_ms, lane, n.kind) for n, lane in zip(notes, lanes)]
        # Deliberately check pairwise conflicts without the production validator.
        valid = True
        for i, a in enumerate(candidate):
            for b in candidate[i + 1:]:
                if a.lane != b.lane:
                    continue
                if a.start_ms == b.start_ms:
                    valid = False
                if a.kind and a.start_ms <= b.start_ms < a.end_ms:
                    valid = False
                if b.kind and b.start_ms <= a.start_ms < b.end_ms:
                    valid = False
        if valid:
            feasible.append((sum(lane >= 2 for lane in lanes),
                             sum(lane != n.lane for n, lane in zip(notes, lanes)),
                             sum(lane % 2 != n.lane % 2 for n, lane in zip(notes, lanes))))
    return min(feasible)


@pytest.mark.parametrize("notes", [
    [Note(100, -1, 3, 0)],
    [Note(100, -1, lane, 0) for lane in range(4)],
    [Note(0, 100, 0, 1), Note(25, -1, 1, 0), Note(25, -1, 2, 0),
     Note(50, -1, 1, 0), Note(50, -1, 3, 0)],
    [Note(0, 100, 3, 1), Note(100, 200, 3, 1), Note(100, -1, 2, 0),
     Note(150, -1, 0, 0), Note(200, -1, 1, 0)],
    [Note(0, 300, 0, 1), Note(0, 200, 1, 1), Note(100, 400, 2, 1),
     Note(100, -1, 3, 0), Note(200, -1, 1, 0)],
])
def test_dynamic_program_matches_independent_exhaustive_oracle(notes):
    candidate, audit = bias_notes(notes)
    assert tuple(audit["objective_values"]) == brute_force_cost(notes)
    validate_notes(candidate)
    assert audit["maximum_active_assignment_states"] <= 24


def test_global_optimization_moves_long_hold_right_to_free_left_hand_for_more_onsets():
    notes = [Note(0, 1000, 0, 1)]
    notes += [Note(time, -1, lane, 0) for time in range(100, 1000, 100) for lane in (1, 2)]
    candidate, audit = bias_notes(notes)
    assert candidate[0].lane >= 2
    assert all(n.lane < 2 for n in candidate[1:])
    assert audit["optimal_right_onsets"] == 1
    assert audit["maximum_left_onsets"] == 18


def test_full_chords_remain_valid_and_unchanged_when_bias_cannot_increase():
    source = encoded([Note(time, -1, lane, 0) for time in (100, 2100, 4100) for lane in range(4)])
    candidate, audit = transform_chart(source)
    assert audit["status"] == "unchanged"
    assert audit["candidate_left_onset_share"] == .5
    for key in source:
        np.testing.assert_array_equal(candidate[key], source[key])


def test_within_hand_lane_index_preserved_when_right_taps_can_move_to_left():
    notes = [Note(100, -1, 2, 0), Note(200, -1, 3, 0)]
    candidate, audit = bias_notes(notes)
    assert [n.lane for n in candidate] == [0, 1]
    assert audit["objective_values"] == [0, 2, 0]


def test_release_time_lane_reuse_and_action_cardinalities():
    source = encoded([Note(100, 2100, 3, 1), Note(2100, 4100, 3, 1),
                      Note(2100, -1, 2, 0), Note(4100, -1, 3, 0)])
    candidate, audit = transform_chart(source)
    assert audit["candidate_left_onset_share"] == 1.0
    assert all(audit["checks"].values())
    before = [[int(v).bit_count() for v in row] for row in source["event_masks"]]
    after = [[int(v).bit_count() for v in row] for row in candidate["event_masks"]]
    assert before == after
    render_chart(candidate)


def test_crossing_holds_timing_resets_and_partial_bars_are_in_scope():
    source = encoded([Note(100, 4300, 3, 1), Note(1000, -1, 2, 0),
                      Note(3100, -1, 0, 0), Note(4200, -1, 1, 0), Note(5100, -1, 3, 0)],
                     [TimingPoint(0, 500, 4), TimingPoint(2900, 400, 3)])
    prepared = prepare_chart(source)
    assert prepared.eligibility["eligible_bars"] == 0
    before = {key: value.copy() for key, value in source.items()}
    candidate, audit = transform_chart(prepared)
    assert audit["status"] == "ok"
    assert audit["eligible_bars"] == audit["total_bars"]
    assert audit["left_onset_share_increase"] > 0
    for key in ("event_time_ms", "event_features", "bar_features", "bar_bounds_ms", "bar_offsets", "timing_points"):
        np.testing.assert_array_equal(candidate[key], source[key])
    np.testing.assert_array_equal(candidate["notes"][:, [0, 1, 3]], source["notes"][:, [0, 1, 3]])
    for key in source:
        np.testing.assert_array_equal(source[key], before[key])
    render_chart(candidate)


def test_repeated_transformation_is_deterministic_and_idempotent():
    source = encoded([Note(time, -1, lane, 0) for time, lane in [(100, 3), (200, 2), (2100, 1), (4100, 3)]])
    first, a = transform_chart(source)
    second, b = transform_chart(source)
    unchanged, c = transform_chart(first)
    assert a == b
    assert c["status"] == "unchanged"
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
        np.testing.assert_array_equal(first[key], unchanged[key])


@pytest.mark.parametrize("notes", [[], [Note(100, -1, 0, 0), Note(100, -1, 0, 0)],
                                   [Note(0, 1000, 0, 1), Note(500, -1, 0, 0)],
                                   [Note(0, 0, 0, 1)], [Note(float("nan"), -1, 0, 0)]])
def test_malformed_source_rejected_without_repair(notes):
    with pytest.raises(ValueError):
        bias_notes(notes)


def test_random_small_valid_charts_match_exhaustive_primary_and_tie_objectives():
    rng = np.random.default_rng(20261207)
    for _ in range(20):
        notes = []
        occupied_until = [-1] * 4
        for time in (0, 100, 200, 300, 400, 500):
            free = [lane for lane in range(4) if occupied_until[lane] <= time]
            if not free:
                continue
            lane = int(rng.choice(free))
            hold = bool(rng.integers(2))
            end = time + int(rng.choice([100, 200, 300])) if hold else -1
            notes.append(Note(time, end, lane, int(hold)))
            occupied_until[lane] = end if hold else time
        _, audit = bias_notes(notes)
        assert tuple(audit["objective_values"]) == brute_force_cost(notes)
