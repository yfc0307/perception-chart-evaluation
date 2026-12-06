import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/prepare_generated_chart_evaluation.py"
spec = importlib.util.spec_from_file_location("prepare_generated", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_verified_copy_is_immutable_and_source_checked(tmp_path):
    source = tmp_path / "source.osu"
    destination = tmp_path / "copy/generated.osu"
    source.write_bytes(b"source content")
    sha = module.sha256_file(source)
    result = module.copy_verified(source, destination, sha)
    assert destination.read_bytes() == source.read_bytes()
    assert result["sha256"] == sha
    assert module.copy_verified(source, destination, sha) == result
    destination.write_bytes(b"different content")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        module.copy_verified(source, destination, sha)
    source.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="Source SHA256 differs"):
        module.copy_verified(source, destination, sha)


def test_encoded_arrays_refuse_stale_overwrite(tmp_path):
    path = tmp_path / "arrays.npz"
    arrays = {"notes": np.array([[100., -1., 0., 0.]])}
    first = module.save_arrays_immutable(path, arrays)
    assert module.save_arrays_immutable(path, arrays) == first
    with pytest.raises(ValueError, match="different encoded arrays"):
        module.save_arrays_immutable(path, {"notes": arrays["notes"] + 1})


def chart_file(tmp_path):
    path = tmp_path / "generated.osu"
    path.write_text("""osu file format v14
[General]
AudioFilename: recording.ogg
Mode:3
[Difficulty]
CircleSize:4
[TimingPoints]
0,500,4,2,1,100,1,0
[HitObjects]
64,192,125.5,1,0,0:0:0:0:
192,192,2100.25,128,0,2750.75:0:0:0:0:
448,192,4550,1,0,0:0:0:0:
""", encoding="utf-8")
    return path


def test_generated_encoding_keeps_raw_timestamps_and_span(tmp_path):
    arrays, chart, audit = module.encode_generated(chart_file(tmp_path), np.array([[0., 500., 4., 0.]]), 5)
    np.testing.assert_array_equal(arrays["notes"][:, 0], [125.5, 2100.25, 4550.])
    assert arrays["notes"][1, 1] == 2750.75
    assert arrays["bar_bounds_ms"].shape == (3, 2)
    descriptors = module.describe(arrays, 2.95, 5)
    assert descriptors["star_rating"] == 2.95  # no new 3-star filter
    assert descriptors["note_count"] == 3
    assert descriptors["hold_fraction"] == 1 / 3
    assert descriptors["note_span_seconds"] == pytest.approx(4.4245)
    assert descriptors["audio_coverage_fraction"] == pytest.approx(4.4245 / 5)


def test_generated_encoding_rejects_wrong_grid_or_out_of_audio(tmp_path):
    path = chart_file(tmp_path)
    with pytest.raises(ValueError, match="timing differs"):
        module.encode_generated(path, np.array([[0., 600., 4., 0.]]), 5)
    with pytest.raises(ValueError, match="outside the source recording"):
        module.encode_generated(path, np.array([[0., 500., 4., 0.]]), 4)
