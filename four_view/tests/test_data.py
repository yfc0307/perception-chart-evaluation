import json
from pathlib import Path

import numpy as np
import pytest

from music_chart.osu import Chart, Note, TimingPoint, encode_chart, make_bars
from fourview.data import FourViewDataset, collate_fourview, prepare_visuals


def make_data(tmp_path, views=("A", "C", "V", "S"), count=2):
    processed, audio, derived = [tmp_path / folder for folder in ("processed", "audio", "views")]
    for folder in (processed, audio, derived / "scores", derived / "hidden"):
        folder.mkdir(parents=True)
    timing = [TimingPoint(0, 500, 4)]
    notes = [Note(100, -1, 0, 0), Note(2500, -1, 1, 0)]
    chart = Chart(Path("unused.osu"), "unused.ogg", {}, notes, timing, 14)
    arrays = encode_chart(chart, make_bars(timing, 100, 2500), timing)
    records, charts = [], []
    for i in range(count):
        rid = f"r{i}"
        records.append({"recording_id": rid, "split_group_id": f"f{i}", "split": "train", "audio_sha256": f"hash{i}"})
        charts.append({"chart_id": f"c{i}", "recording_id": rid, "split": "train", "chart_cache_path": f"c{i}.npz"})
        np.savez(processed / f"c{i}.npz", **arrays)
        np.savez(audio / f"{rid}.npz", features=np.ones((4, 8), np.float32), times=np.arange(4, dtype=np.float32),
                 metadata=np.array(json.dumps({"audio_sha256": f"hash{i}"})))
    (processed / "recordings.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    (processed / "charts.jsonl").write_text("\n".join(map(json.dumps, charts)), encoding="utf-8")
    return {"data": {"processed_dir": str(processed), "audio_cache_dir": str(audio), "view_cache_dir": str(derived)},
            "model": {"views": list(views), "hidden_feature_dim": 6}, "render": {"height": 32, "width": 32}}


def score(config, i, events=None, status="ok", fingerprint="v1", sha=None):
    np.savez(Path(config["data"]["view_cache_dir"]) / "scores" / f"r{i}.npz",
             note_events=np.asarray([] if events is None else events, np.float32).reshape(-1, 5), duration=np.array(12.0),
             metadata=np.array(json.dumps({"audio_sha256": sha or f"hash{i}", "status": status, "extractor_fingerprint": fingerprint})))


def test_empty_success_failed_and_missing_are_distinct(tmp_path):
    config = make_data(tmp_path, count=3)
    score(config, 0)
    score(config, 1, status="failed")
    with pytest.raises(FileNotFoundError, match="Missing 1 scores caches"):
        FourViewDataset(config, "train")
    config["data"]["allow_missing_views"] = True
    data = FourViewDataset(config, "train")
    batch = collate_fourview([data[i] for i in range(3)])
    assert len(data) == 3
    assert batch["score_available"].tolist() == [True, False, False]
    assert not batch["score_mask"].any()
    assert batch["score_features"].shape == (3, 1, 5)
    assert batch["score_durations"].tolist() == [12.0, 0.0, 0.0]
    assert batch["bar_images"].shape == (6, 3, 32, 32)


def test_cache_identity_and_extractor_consistency(tmp_path):
    config = make_data(tmp_path)
    score(config, 0)
    score(config, 1, sha="wrong")
    with pytest.raises(ValueError, match="Stale audio identity"):
        FourViewDataset(config, "train")
    score(config, 1, fingerprint="v2")
    with pytest.raises(ValueError, match="Mixed or stale"):
        FourViewDataset(config, "train")


def test_complete_transcription_and_fixed_audio_windows(tmp_path):
    config = make_data(tmp_path, count=1)
    score(config, 0, [[0.2, 0.4, 60, 0, 0], [5.4, 0.3, 64, 24, 0], [10.2, 0.7, 36, 128, 1]])
    data = FourViewDataset(config, "train")
    item = data[0]
    before = item["score_events"].copy()
    batch = collate_fourview([item])
    assert batch["score_mask"].sum() == 3
    np.testing.assert_allclose(batch["score_times"][0], [0.2, 5.4, 10.2])
    np.testing.assert_allclose(batch["score_features"][0, :, 0], [0.04, 0.08, 0.04], atol=1e-6)
    assert batch["score_durations"].item() == 12
    assert item["chart"]["bar_bounds_ms"][-1, 1] == 4000
    np.testing.assert_array_equal(item["score_events"], before)


def test_invalid_score_duration_not_silently_clipped(tmp_path):
    config = make_data(tmp_path, count=1)
    score(config, 0, [[11.5, 1, 60, 0, 0]])
    with pytest.raises(ValueError, match="durations"):
        FourViewDataset(config, "train")[0]


def test_zero_duration_estimates_survive_cache_dataset_and_collation(tmp_path):
    config = make_data(tmp_path, views=("A", "C", "S"), count=1)
    # Raw teacher outputs can contain an immediate pitched retrigger and an
    # instantaneous percussion estimate. Neither may be dropped or lengthened.
    expected = np.asarray([[0.2, 0.0, 60, 0, 0], [0.2, 0.4, 60, 0, 0],
                           [5.4, 0.0, 36, 128, 1]], dtype=np.float32)
    score(config, 0, expected)
    item = FourViewDataset(config, "train")[0]
    np.testing.assert_array_equal(item["score_events"], expected)
    batch = collate_fourview([item])
    assert batch["score_available"].tolist() == [True]
    assert batch["score_mask"].sum().item() == 3
    np.testing.assert_array_equal(batch["score_times"][0], expected[:, 0])
    np.testing.assert_array_equal(batch["score_features"][0, :, 1], expected[:, 1])
    assert batch["score_durations"].item() == 12.0
    score(config, 0, [[0.2, -0.01, 60, 0, 0]])
    with pytest.raises(ValueError, match="durations"):
        FourViewDataset(config, "train")[0]


def test_visual_cache_prepare_reuse_and_stale_guard(tmp_path):
    config = make_data(tmp_path, views=("A", "C", "V"))
    report = prepare_visuals(config)
    assert report["created"] == 2 and report["bars"] == 4
    assert prepare_visuals(config)["reused"] == 2
    data = FourViewDataset(config, "train")
    assert data[0]["bar_images"].shape == (2, 3, 32, 32)
    config["render"]["height"] = 64
    with pytest.raises(ValueError, match="renderer/settings"):
        prepare_visuals(config)
    with pytest.raises(ValueError, match="Stale rendered"):
        FourViewDataset(config, "train")[0]


def test_hidden_missing_view_and_normalization(tmp_path):
    config = make_data(tmp_path, views=("H", "C"), count=2)
    path = Path(config["data"]["view_cache_dir"]) / "hidden"
    for i, status in enumerate(("ok", "failed")):
        np.savez(path / f"r{i}.npz", features=np.ones((2, 6), np.float32), times=np.array([0.5, 1.5]), duration=np.array(2.0),
                 metadata=np.array(json.dumps({"audio_sha256": f"hash{i}", "status": status, "extractor_fingerprint": "v1"})))
    data = FourViewDataset(config, "train")
    batch = collate_fourview([data[0], data[1]])
    assert batch["hidden_features"].shape == (2, 2, 6)
    assert batch["hidden_available"].tolist() == [True, False]
    assert batch["hidden_mask"].tolist() == [[True, True], [False, False]]


def test_amt_manifest_binds_cache_fingerprint(tmp_path):
    config = make_data(tmp_path, count=1)
    score(config, 0, fingerprint="old")
    manifest = Path(config["data"]["view_cache_dir"]) / "amt_extraction.json"
    manifest.write_text(json.dumps({"extractor_fingerprint": "new"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed or stale"):
        FourViewDataset(config, "train")


def test_tampered_rendered_pixels_rejected(tmp_path):
    config = make_data(tmp_path, views=("A", "C", "V"), count=1)
    prepare_visuals(config)
    path = Path(config["data"]["view_cache_dir"]) / "visual" / "c0.npz"
    with np.load(path, allow_pickle=False) as cache:
        payload = {key: cache[key] for key in cache.files}
    payload["images"][0, :, 0, 0] = 123
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match="checksum"):
        FourViewDataset(config, "train")[0]
