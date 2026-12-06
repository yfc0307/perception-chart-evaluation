from pathlib import Path

import numpy as np
import pytest

from music_chart.osu import Chart, Note, TimingPoint, encode_chart, make_bars
from fourview.render import RenderConfig, chart_content_fingerprint, render_chart


def encoded(notes, timing=None):
    points = timing or [TimingPoint(0, 500, 4)]
    chart = Chart(Path("unused.osu"), "unused.ogg", {}, notes, points, 14)
    return encode_chart(chart, make_bars(points, min(n.start_ms for n in notes), chart.last_event_ms), points)


def test_crossing_holds_release_restart_and_silence():
    chart = encoded([Note(500, 4000, 0, 1), Note(4000, 6000, 0, 1)])
    image, audit = render_chart(chart)
    assert image.shape == (4, 3, 256, 64)
    assert image.dtype == np.uint8
    # Second bar contains only a continuous body, plus explicit carry markers.
    assert (image[1, :, 100, 8] == [0, 100, 0]).all()
    assert (image[1, :, 0, 0] == [255, 255, 0]).all()
    assert (image[1, :, 255, 0] == [255, 255, 0]).all()
    # Boundary release is assigned to its new bar, alongside the restart.
    assert (image[2, :, 0, 3] == [255, 255, 180]).all()
    assert (image[3, :, 0, 3] == [255, 64, 180]).all()
    assert not image[3, :, 10:, :].any()
    assert audit["lane_actions"] == 4
    assert audit["onset_pixel_collisions"] == 0


def test_empty_bars_and_partial_timing_fragments_are_retained():
    chart = encoded([Note(0, -1, 0, 0), Note(4600, -1, 3, 0)],
                    [TimingPoint(0, 500, 4), TimingPoint(2500, 400, 3)])
    image, audit = render_chart(chart)
    assert image.shape[0] == 4
    assert not image[1:3].any()
    assert audit["event_rows"] == 2
    assert image[0, 2, 0, 3] == 255


def test_renderer_deterministic_no_input_mutation_and_lane_sensitivity():
    a = encoded([Note(0, -1, 0, 0), Note(500, -1, 1, 0)])
    before = {k: v.copy() for k, v in a.items()}
    images, audit = render_chart(a)
    np.testing.assert_array_equal(images, render_chart(a)[0])
    for key in a:
        np.testing.assert_array_equal(a[key], before[key])
    b = encoded([Note(0, -1, 0, 0), Note(500, -1, 0, 0)])
    assert not np.array_equal(images, render_chart(b)[0])
    assert chart_content_fingerprint(a) != chart_content_fingerprint(b)


def test_raster_collisions_are_reported_without_changing_event_inputs():
    chart = encoded([Note(0, -1, 0, 0), Note(1, -1, 0, 0), Note(500, -1, 1, 0)])
    image, audit = render_chart(chart)
    assert audit["onset_pixel_collisions"] == 1
    assert audit["same_action_pixel_collisions"] == 1
    assert len(chart["event_masks"]) == 3


def test_invalid_hold_state_rejected():
    chart = encoded([Note(500, 4000, 0, 1)])
    chart["bar_hold"][0, 1] = 0
    with pytest.raises(ValueError, match="Carry-out"):
        render_chart(chart)


def test_invalid_image_size_rejected():
    with pytest.raises(ValueError):
        RenderConfig(width=63)


def test_minimum_width_still_renders_note_heads():
    chart = encoded([Note(0, -1, 0, 0), Note(500, -1, 3, 0)])
    image, _ = render_chart(chart, RenderConfig(height=8, width=16))
    assert image[0, :, 0, :4].any()
    assert image[0, :, 2, 12:].any()
