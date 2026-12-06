from pathlib import Path

import numpy as np
import pytest

from music_chart.osu import Chart, Note, TimingPoint, encode_chart, make_bars
from fourview.bar_shuffle import prepare_chart
from fourview.lane_perturbation import transform_chart, NONIDENTITY_PERMUTATIONS
from fourview.render import render_chart


def encoded(notes, points=None):
    points = points or [TimingPoint(0, 500, 4)]
    notes = sorted(notes, key=lambda n: n.start_ms)
    chart = Chart(Path("unused.osu"), "unused.ogg", {}, notes, points, 14)
    bars = make_bars(points, min(n.start_ms for n in notes), chart.last_event_ms)
    return encode_chart(chart, bars, points)


def source_with_crossing_hold():
    notes = [Note(2000*i + 100 + 13*i, -1, 3, 0) for i in range(10)]
    notes += [Note(2500, 6000, 0, 1), Note(10500, 11000, 1, 1), Note(12500, -1, 2, 0)]
    return encoded(notes)


def reverse_mask(value):
    return sum((1 << (3-lane)) for lane in range(4) if int(value) & (1 << lane))


def test_global_mirror_remaps_crossing_holds_and_is_an_involution():
    source = source_with_crossing_hold()
    mirrored, audit = transform_chart(source, "global_mirror", 3)
    assert audit["status"] == "ok"
    assert audit["eligible_bars"] == audit["total_bars"]
    np.testing.assert_array_equal(mirrored["notes"][:, [0, 1, 3]], source["notes"][:, [0, 1, 3]])
    np.testing.assert_array_equal(mirrored["notes"][:, 2], 3-source["notes"][:, 2])
    expected_carry = np.vectorize(reverse_mask)(source["bar_hold"])
    np.testing.assert_array_equal(mirrored["bar_hold"], expected_carry)
    np.testing.assert_array_equal(mirrored["event_masks"], np.vectorize(reverse_mask)(source["event_masks"]))
    assert np.any(mirrored["bar_hold"] != source["bar_hold"])
    render_chart(mirrored)
    restored, _ = transform_chart(mirrored, "global_mirror", 999)
    for key in source:
        np.testing.assert_array_equal(restored[key], source[key])


@pytest.mark.parametrize("mode", ["bar_mirror", "bar_permutation"])
def test_local_changes_preserve_timing_crossing_holds_and_fixed_bars(mode):
    source = source_with_crossing_hold()
    before = {k: v.copy() for k, v in source.items()}
    prepared = prepare_chart(source)
    candidate, audit = transform_chart(prepared, mode, 123)
    assert candidate is not None
    assert audit["eligible_indices"] == prepared.eligibility["eligible_indices"]
    assert set(audit["changed_bar_indices"]) <= set(prepared.eligibility["eligible_indices"])
    fixed = set(range(len(source["bar_hold"]))) - set(prepared.eligibility["eligible_indices"])
    for i in fixed:
        a, b = source["bar_offsets"][i:i+2]
        np.testing.assert_array_equal(candidate["event_masks"][a:b], source["event_masks"][a:b])
    np.testing.assert_array_equal(candidate["bar_hold"], source["bar_hold"])
    # Start, duration and note type remain exactly unchanged, including chord rows.
    np.testing.assert_array_equal(candidate["notes"][:, [0, 1, 3]], source["notes"][:, [0, 1, 3]])
    for key in ("event_time_ms", "event_features", "bar_features", "bar_offsets", "bar_bounds_ms", "timing_points"):
        np.testing.assert_array_equal(candidate[key], source[key])
    assert audit["checks"]["lane_agnostic_note_and_release_times_preserved"]
    assert audit["label"] == "lane_layout_diagnostic_not_quality_negative"
    render_chart(candidate)
    for key in source:
        np.testing.assert_array_equal(source[key], before[key])


def test_symmetric_chords_are_not_reported_as_changed_content():
    source = encoded([Note(2000*i+100, -1, lane, 0) for i in range(7) for lane in range(4)])
    for mode in ("global_mirror", "bar_mirror", "bar_permutation"):
        candidate, audit = transform_chart(source, mode, 123)
        assert candidate is None
        assert audit["reason"] == "content_unchanged"
        assert audit["changed_note_count"] == 0
        assert audit["actual_changed_fraction"] == 0


def test_global_control_works_when_no_local_bar_is_eligible():
    source = encoded([Note(100, 4100, 0, 1), Note(2100, -1, 3, 0)])
    assert prepare_chart(source).eligibility["eligible_bars"] == 0
    candidate, audit = transform_chart(source, "global_mirror", 1)
    assert candidate is not None
    render_chart(candidate)
    for mode in ("bar_mirror", "bar_permutation"):
        candidate, audit = transform_chart(source, mode, 1)
        assert candidate is None
        assert audit["reason"] == "no_eligible_local_bar"


@pytest.mark.parametrize("mode", ["global_mirror", "bar_mirror", "bar_permutation"])
def test_seeded_transform_is_deterministic_and_does_not_modify_input(mode):
    source = source_with_crossing_hold()
    a, aa = transform_chart(source, mode, 666)
    b, bb = transform_chart(source, mode, 666)
    assert aa == bb
    assert a is not None and b is not None
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_permutation_set_is_all_23_nonidentity_bijections():
    assert len(NONIDENTITY_PERMUTATIONS) == len(set(NONIDENTITY_PERMUTATIONS)) == 23
    assert (0, 1, 2, 3) not in NONIDENTITY_PERMUTATIONS
    assert all(sorted(p) == [0, 1, 2, 3] for p in NONIDENTITY_PERMUTATIONS)
    source = source_with_crossing_hold()
    _, audit = transform_chart(source, "bar_permutation", 9)
    assert audit["selected_bar_count"] == audit["eligible_bars"]
    assert all(tuple(p) in NONIDENTITY_PERMUTATIONS for p in audit["destination_lane_for_source_lane"].values())


def test_bar_mirror_samples_each_bar_instead_of_forcing_all_changed():
    source = encoded([Note(i*2000+100, -1, 0, 0) for i in range(30)])
    _, audit = transform_chart(source, "bar_mirror", 19)
    assert 0 < audit["selected_bar_count"] < audit["eligible_bars"]
    assert audit["selection_probability"] == .5
    assert audit["changed_note_count"] == audit["selected_bar_count"]


def test_mixed_tap_hold_chord_cardinalities_preserved_exactly():
    notes = [Note(i*2000+100, -1, 3, 0) for i in range(8)]
    notes += [Note(4500, -1, 0, 0), Note(4500, 4900, 1, 1),
              Note(4500, 5100, 2, 1), Note(4900, -1, 3, 0)]
    source = encoded(notes)
    for mode in ("global_mirror", "bar_mirror", "bar_permutation"):
        candidate, audit = transform_chart(source, mode, 123)
        assert candidate is not None
        before = [[int(v).bit_count() for v in row] for row in source["event_masks"]]
        after = [[int(v).bit_count() for v in row] for row in candidate["event_masks"]]
        assert before == after
        np.testing.assert_array_equal(candidate["notes"][:, [0, 1, 3]], source["notes"][:, [0, 1, 3]])
        assert all(audit["checks"].values())
        render_chart(candidate)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        transform_chart(source_with_crossing_hold(), "reverse_time", 0)
