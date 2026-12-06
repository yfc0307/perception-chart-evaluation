from pathlib import Path

import numpy as np
import pytest

from music_chart.osu import Chart, Note, TimingPoint, encode_chart, make_bars
from fourview.bar_shuffle import prepare_chart, shuffle_chart, validate_notes
from fourview.render import render_chart


def encoded(notes, timing=None):
    points = timing or [TimingPoint(0, 500, 4)]
    notes = sorted(notes, key=lambda n: n.start_ms)
    chart = Chart(Path("unused.osu"), "unused.ogg", {}, notes, points, 14)
    return encode_chart(chart, make_bars(points, min(n.start_ms for n in notes), chart.last_event_ms), points)


def sample():
    notes = [Note(2000 * i + 100 + 37 * i, -1, i % 4, 0) for i in range(9)]
    notes += [Note(4500, 4750, 3, 1), Note(8500, 9000, 3, 1)]
    return encoded(notes)


def test_shuffle_preserves_notes_grid_and_input_but_changes_content_and_images():
    source = sample()
    before = {key: value.copy() for key, value in source.items()}
    context = prepare_chart(source)
    for key in source:
        np.testing.assert_array_equal(context.original_arrays[key], source[key])
    changed, audit = shuffle_chart(context, 1.0, 100)
    assert audit["status"] == "ok"
    assert audit["selected_bar_count"] == 7
    assert audit["changed_bar_count"] == 7
    assert audit["actual_changed_fraction"] == 7 / 9
    assert audit["candidate_notes_sha256"] != audit["source_notes_sha256"]
    assert len(changed["notes"]) == len(source["notes"])
    assert (changed["notes"][:, 3] == 1).sum() == 2
    np.testing.assert_allclose(sorted(n[1] - n[0] for n in changed["notes"] if n[3]), [250, 500])
    np.testing.assert_array_equal(changed["bar_bounds_ms"], source["bar_bounds_ms"])
    np.testing.assert_array_equal(changed["timing_points"], source["timing_points"])
    np.testing.assert_array_equal(changed["bar_features"], source["bar_features"])
    for key in source:
        np.testing.assert_array_equal(source[key], before[key])
    assert not np.array_equal(render_chart(source)[0], render_chart(changed)[0])
    # First/last bars and their events cannot change the chart's coverage.
    assert audit["destination_to_source"][0] == 0
    assert audit["destination_to_source"][-1] == 8
    np.testing.assert_array_equal(changed["notes"][[0, -1]], source["notes"][[0, -1]])


def test_deterministic_and_recomputes_temporal_deltas():
    source = sample()
    a, first = shuffle_chart(source, .25, 42)
    b, second = shuffle_chart(source, .25, 42)
    assert first == second
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    actual_deltas = np.diff(a["event_time_ms"], prepend=a["event_time_ms"][0])
    np.testing.assert_allclose(a["event_features"][:, 3], actual_deltas / 1000, rtol=1e-6)
    np.testing.assert_allclose(a["event_features"][:, 5], np.log1p(actual_deltas), rtol=1e-6)
    assert first["selected_bar_count"] == 2
    assert first["selected_fraction_of_eligible"] == 2 / 7


def test_crossing_hold_and_release_exactly_on_boundary_stay_fixed():
    notes = [Note(2000 * i + 100, -1, 3, 0) for i in range(10)]
    notes += [Note(2500, 6000, 0, 1)]
    source = encoded(notes)
    prepared = prepare_chart(source)
    # Hold spans bars 1/2; its release at 6000 belongs to bar 3.
    for index in (1, 2, 3):
        assert "hold_crosses_boundary_including_boundary_release" in prepared.eligibility["excluded_indices_with_reasons"][str(index)]
    result, audit = shuffle_chart(prepared, 1, 22)
    # Other bars have identical content: add distinct eligible content first.
    if result is None:
        notes.append(Note(10500, -1, 2, 0))
        source = encoded(notes)
        result, audit = shuffle_chart(source, 1, 22)
    assert audit["status"] == "ok"
    for index in (1, 2, 3):
        assert audit["destination_to_source"][index] == index
    np.testing.assert_array_equal(result["notes"][result["notes"][:, 3] == 1], [[2500, 6000, 0, 1]])
    np.testing.assert_array_equal(result["bar_hold"], source["bar_hold"])


def test_partial_bars_and_timing_reset_neighbours_cannot_move():
    points = [TimingPoint(0, 500, 4), TimingPoint(6500, 400, 3)]
    notes = [Note(100, -1, 0, 0), Note(2100, -1, 1, 0), Note(4200, -1, 2, 0),
             Note(6200, -1, 0, 0), Note(6700, -1, 1, 0), Note(8000, -1, 2, 0),
             Note(9300, -1, 3, 0), Note(10400, -1, 0, 0), Note(11600, -1, 1, 0)]
    source = encoded(notes, points)
    prepared = prepare_chart(source)
    reasons = prepared.eligibility["excluded_indices_with_reasons"]
    assert "partial_bar" in reasons["3"]
    assert "adjacent_timing_reset" in reasons["3"]
    assert "adjacent_timing_reset" in reasons["4"]
    result, audit = shuffle_chart(prepared, 1, 10)
    assert audit["status"] == "ok"
    permutation = audit["destination_to_source"]
    for destination, source_index in enumerate(permutation):
        np.testing.assert_array_equal(result["bar_features"][destination, :4], source["bar_features"][source_index, :4])
    assert permutation[3:5] == [3, 4]


def test_repeated_patterns_are_not_falsely_counted_as_negative_content():
    source = encoded([Note(2000 * i + 100, -1, 0, 0) for i in range(6)])
    result, audit = shuffle_chart(source, 1, 0, max_attempts=3)
    assert result is None
    assert audit["status"] == "skipped"
    assert audit["reason"] == "content_identical_permutation"
    assert audit["attempts"] == 3


def test_insufficient_bars_are_explicitly_skipped():
    result, audit = shuffle_chart(encoded([Note(100, -1, 0, 0), Note(2100, -1, 1, 0)]), 1, 1)
    assert result is None
    assert audit["reason"] == "no_compatible_bar_group"
    assert audit["eligible_bars"] == 0


def test_corrupted_cached_features_fail_identity_check():
    source = sample()
    source["event_features"][0, 0] += .1
    with pytest.raises(ValueError, match="Identity re-encoding"):
        prepare_chart(source)


@pytest.mark.parametrize("notes, message", [
    ([Note(10, -1, 0, 0), Note(10, -1, 0, 0)], "Duplicate"),
    ([Note(10, 100, 0, 1), Note(50, -1, 0, 0)], "occupancy"),
    ([Note(10, 10, 0, 1)], "duration"),
    ([Note(10, -1, 4, 0)], "lane"),
])
def test_invalid_note_structures_rejected(notes, message):
    with pytest.raises(ValueError, match=message):
        validate_notes(notes)


def test_fractional_grid_preserves_hold_durations_and_validity():
    points = [TimingPoint(13, 60000 / 173, 4)]
    duration = points[0].beat_length_ms * 4
    notes = [Note(13 + i * duration + 50 + i, -1, i % 4, 0) for i in range(10)]
    notes += [Note(13 + 3 * duration + 500, 13 + 3 * duration + 800, 2, 1)]
    source = encoded(notes, points)
    result, audit = shuffle_chart(source, 1, 7)
    assert audit["status"] == "ok"
    assert audit["checks"]["within_bar_content_preserved"]
    hold = result["notes"][result["notes"][:, 3] == 1][0]
    assert hold[1] - hold[0] == pytest.approx(300, abs=1e-9)


@pytest.mark.parametrize("fraction", [0, -1, 1.01, float("nan")])
def test_invalid_strength_rejected(fraction):
    with pytest.raises(ValueError, match="fraction"):
        shuffle_chart(sample(), fraction, 1)
