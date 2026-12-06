"""End-to-end contracts on tiny synthetic charts; these are not research scores."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from music_chart.osu import Chart, Note, TimingPoint, encode_chart, make_bars
from fourview.config import load_config, validate_config
from fourview.data import FourViewDataset
from fourview.evaluate import evaluate, evaluate_model
from fourview.models import FourViewModel
from fourview.provenance import environment, verify_checkpoint_inputs
from fourview.train import train


def tiny_corpus(tmp_path, *, views=("A", "C", "V"), epochs=1):
    processed, audio, cache = [tmp_path / name for name in ("processed", "audio", "views")]
    for folder in (processed, audio, cache / "scores"):
        folder.mkdir(parents=True)
    rng = np.random.default_rng(91)
    records, charts = [], []
    for index, split in enumerate(["train"] * 3 + ["val"] * 2 + ["test"] * 2):
        rid, family = f"r{index}", f"family{index}"
        records.append({"recording_id": rid, "split_group_id": family, "split": split,
                        "audio_sha256": f"audiohash{index}"})
        np.savez(audio / f"{rid}.npz", features=rng.normal(size=(5, 8)).astype(np.float32),
                 times=np.linspace(.2, 2.8, 5, dtype=np.float32),
                 metadata=np.array(json.dumps({"audio_sha256": f"audiohash{index}"})))
        timing = [TimingPoint(0, 500, 4)]
        for variant in range(2):
            cid = f"c{index}_{variant}"
            notes = [Note(100, -1, (index + variant) % 4, 0),
                     Note(500, 2200, (index + variant + 1) % 4, 1),
                     Note(2600, -1, (index + variant + 2) % 4, 0)]
            chart = Chart(Path("synthetic.osu"), "synthetic.ogg", {}, notes, timing, 14)
            arrays = encode_chart(chart, make_bars(timing, 100, 2600), timing)
            np.savez(processed / f"{cid}.npz", **arrays)
            charts.append({"chart_id": cid, "recording_id": rid, "split_group_id": family,
                           "split": split, "chart_cache_path": f"{cid}.npz"})
        np.savez(cache / "scores" / f"{rid}.npz",
                 note_events=np.array([[.1, .2, 60 + index, 0, 0], [2.5, .2, 64 + index, 0, 0]], np.float32),
                 duration=np.array(3.0), metadata=np.array(json.dumps({
                     "audio_sha256": f"audiohash{index}", "status": "ok", "extractor_fingerprint": "synthetic_fixture_v1"})))
    (processed / "recordings.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    (processed / "charts.jsonl").write_text("\n".join(map(json.dumps, charts)), encoding="utf-8")
    (processed / "split_manifest.json").write_text(json.dumps({"fixture": True}), encoding="utf-8")
    (audio / "extraction_config.json").write_text(json.dumps({"fixture": True, "feature_dim": 8}), encoding="utf-8")
    return {
        "data": {"processed_dir": str(processed), "audio_cache_dir": str(audio), "view_cache_dir": str(cache)},
        "render": {"height": 32, "width": 32},
        "model": {"views": list(views), "hidden_dim": 16, "embedding_dim": 8,
                  "audio_feature_dim": 8, "event_feature_dim": 6, "bar_feature_dim": 8,
                  "bar_layers": 1, "chart_layers": 1, "audio_layers": 1, "heads": 2,
                  "ff_dim": 32, "dropout": .1, "bar_microbatch_size": 4,
                  "visual_microbatch_size": 4, "score_layers": 1, "score_window_layers": 1},
        "training": {"seed": 123, "epochs": epochs, "batch_size": 2, "lr": .001,
                     "weight_decay": .01, "warmup_fraction": 0, "num_threads": 1,
                     "num_workers": 0, "device": "cpu", "precision": "fp32", "patience": 0},
        "evaluation": {"batch_size": 2, "selection_pair": "A-C"},
        "run_dir": str(tmp_path / "run"),
    }


def test_complete_training_checkpoint_and_independent_full_galleries(tmp_path):
    config = tiny_corpus(tmp_path, views=("A", "S", "C", "V"))
    result = train(config)
    assert result["stop_reason"] == "epochs_complete"
    assert result["global_step"] >= 1
    assert result["train_recordings"] == 3
    assert result["evaluation_recordings"] == 2
    assert result["provenance"]["smoke_or_diagnostic"] is False
    checkpoint = Path(config["run_dir"]) / "best.pt"
    scores = tmp_path / "heldout_scores.npz"
    report = evaluate(config, checkpoint, split="test", scores_output=scores)
    assert report["counts"] == {"audio": 2, "charts": 4, "recordings": 2}
    assert report["pairs"]["A-C"]["counts"] == report["pairs"]["A-V"]["counts"] == report["pairs"]["fused"]["counts"]
    with np.load(scores, allow_pickle=False) as cache:
        assert cache["scores_A_C"].shape == (2, 4)
        assert cache["embeddings_A"].shape == (2, 8)
        assert cache["embeddings_C"].shape == (4, 8)
        assert cache["chart_recording_ids"].tolist() == ["r5", "r5", "r6", "r6"]
        assert cache["audio_ids"].tolist() == ["r5", "r6"]
    # The validation selection is not a test-based checkpoint selector.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["provenance"]["evaluation_split"] == "validation"
    assert state["provenance"]["test_used_for_selection"] is False
    assert state["evaluation"]["counts"]["charts"] == 4


def test_diagnostic_checkpoint_is_not_heldout_result(tmp_path):
    config = tiny_corpus(tmp_path)
    train(config, max_steps=1, overfit_recordings=2)
    with pytest.raises(ValueError, match="smoke/overfit"):
        evaluate(config, Path(config["run_dir"]) / "best.pt", split="test")


def test_resume_matches_uninterrupted_training_at_epoch_boundary(tmp_path, monkeypatch):
    import fourview.train as training_module

    config = tiny_corpus(tmp_path, epochs=2)
    full = train(config)
    expected = torch.load(Path(config["run_dir"]) / "latest.pt", map_location="cpu", weights_only=False)
    resumed_config = copy.deepcopy(config)
    resumed_config["run_dir"] = str(tmp_path / "resumed")
    save = training_module._atomic_checkpoint

    class SimulatedInterruption(RuntimeError):
        pass

    def save_then_interrupt(destination, state):
        save(destination, state)
        if Path(destination).name == "latest.pt" and state["epoch"] == 0:
            raise SimulatedInterruption("Saved first epoch before process interruption")

    with monkeypatch.context() as context:
        context.setattr(training_module, "_atomic_checkpoint", save_then_interrupt)
        with pytest.raises(SimulatedInterruption):
            train(resumed_config)
    latest = Path(resumed_config["run_dir"]) / "latest.pt"
    resumed = train(resumed_config, resume=latest)
    actual = torch.load(latest, map_location="cpu", weights_only=False)
    assert resumed["global_step"] == full["global_step"]
    assert actual["model"].keys() == expected["model"].keys()
    for name, value in actual["model"].items():
        torch.testing.assert_close(value, expected["model"][name], rtol=0, atol=0, msg=name)


def test_failed_transcription_keeps_full_gallery_with_audio_fallback(tmp_path):
    config = tiny_corpus(tmp_path, views=("A", "C", "V", "S"))
    path = Path(config["data"]["view_cache_dir"]) / "scores" / "r5.npz"
    with np.load(path, allow_pickle=False) as cached:
        values = {key: cached[key] for key in cached.files}
    metadata = json.loads(str(values["metadata"].item()))
    metadata["status"] = "failed"
    values["metadata"] = np.array(json.dumps(metadata))
    np.savez(path, **values)
    dataset = FourViewDataset(config, "test")
    model = FourViewModel(config["model"])
    model.train()
    scores = tmp_path / "missing_view_scores.npz"
    report = evaluate_model(model, dataset, batch_size=2, scores_output=scores)
    assert model.training  # Evaluation restores the caller's mode.
    assert report["counts"] == {"audio": 2, "charts": 4, "recordings": 2}
    assert report["coverage"]["S"] == {"available": 1, "total": 2}
    assert report["pairs"]["S-C"]["status"] == "incomplete_view_coverage"
    assert report["pairs"]["fused"]["counts"] == report["counts"]
    with np.load(scores, allow_pickle=False) as cache:
        assert cache["scores_fused"].shape == (2, 4)
        np.testing.assert_allclose(cache["scores_fused"][0],
                                   .5 * (cache["scores_A_C"][0] + cache["scores_A_V"][0]), atol=1e-6)


def test_checkpoint_manifest_and_derived_cache_tampering_rejected(tmp_path):
    config = tiny_corpus(tmp_path, views=("A", "C", "S"))
    dataset = FourViewDataset(config, "train")
    saved = environment(config, (dataset,))
    verify_checkpoint_inputs(saved)
    path = Path(config["data"]["view_cache_dir"]) / "scores" / "r0.npz"
    original = path.read_bytes()
    path.write_bytes(original + b"unexpected replacement")
    with pytest.raises(ValueError, match="Checkpoint input changed"):
        verify_checkpoint_inputs(saved)
    path.write_bytes(original)
    manifest = Path(config["data"]["processed_dir"]) / "split_manifest.json"
    manifest.write_text(json.dumps({"fixture": "changed"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Checkpoint input changed"):
        verify_checkpoint_inputs(saved)


def test_config_paths_and_output_isolation(tmp_path):
    config = tiny_corpus(tmp_path)
    config["data"]["processed_dir"] = "processed"
    config["data"]["audio_cache_dir"] = "audio"
    config["data"]["view_cache_dir"] = "views"
    config["run_dir"] = "run"
    folder = tmp_path / "configs"
    folder.mkdir()
    path = folder / "test.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    loaded = load_config(path)
    assert Path(loaded["data"]["processed_dir"]) == tmp_path / "processed"
    assert Path(loaded["run_dir"]) == tmp_path / "run"
    loaded["data"]["view_cache_dir"] = str(tmp_path / "processed" / "derived")
    with pytest.raises(ValueError, match="separate"):
        validate_config(loaded)


def test_ordinary_training_rejects_entirely_failed_configured_score_view(tmp_path):
    config = tiny_corpus(tmp_path, views=("A", "C", "S"))
    for index in range(3):
        path = Path(config["data"]["view_cache_dir"]) / "scores" / f"r{index}.npz"
        with np.load(path, allow_pickle=False) as cached:
            values = {key: cached[key] for key in cached.files}
        metadata = json.loads(str(values["metadata"].item()))
        metadata["status"] = "failed"
        values["metadata"] = np.array(json.dumps(metadata))
        np.savez(path, **values)
    with pytest.raises(ValueError, match="no successful train extraction"):
        train(config)


def test_evaluation_rejects_different_teacher_on_new_test_recordings(tmp_path):
    config = tiny_corpus(tmp_path, views=("A", "C", "S"))
    train(config)
    for index in (5, 6):
        path = Path(config["data"]["view_cache_dir"]) / "scores" / f"r{index}.npz"
        with np.load(path, allow_pickle=False) as cached:
            values = {key: cached[key] for key in cached.files}
        metadata = json.loads(str(values["metadata"].item()))
        metadata["extractor_fingerprint"] = "another_teacher_fixture_v2"
        values["metadata"] = np.array(json.dumps(metadata))
        np.savez(path, **values)
    with pytest.raises(ValueError, match="extractors differ from training"):
        evaluate(config, Path(config["run_dir"]) / "best.pt", split="test")
