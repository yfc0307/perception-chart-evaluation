"""The public analysis rejects corrupted inputs and mismatched identities."""
from pathlib import Path
import importlib.util
import json

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("public_reproduction", ROOT / "scripts/reproduce_results.py")
PUBLIC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PUBLIC)


def make_export(tmp_path):
    file = tmp_path / "data/input.json"
    file.parent.mkdir()
    file.write_text('{"value": 1}', encoding="utf-8")
    manifest = tmp_path / PUBLIC.MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"public_files": {"data/input.json": {
        "sha256": PUBLIC.sha256(file), "bytes": file.stat().st_size}}}), encoding="utf-8")
    return file


def test_rejects_tampered_input_even_if_size_is_unchanged(tmp_path):
    file = make_export(tmp_path)
    assert PUBLIC.verify_export(tmp_path)["public_files_verified"] == 1
    file.write_text('{"value": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        PUBLIC.verify_export(tmp_path)


def test_rejects_missing_input(tmp_path):
    file = make_export(tmp_path)
    file.unlink()
    with pytest.raises(ValueError, match="Missing exported file"):
        PUBLIC.verify_export(tmp_path)


def test_rejects_input_omitted_from_hash_manifest(tmp_path):
    make_export(tmp_path)
    with pytest.raises(ValueError, match="absent from the public export manifest"):
        PUBLIC.verify_export(tmp_path, ["data/unlisted.json"])


def test_rejects_path_escape(tmp_path):
    with pytest.raises(ValueError, match="Invalid public relative path"):
        PUBLIC.public_path(tmp_path, "../outside.json")


def test_rejects_recomputed_output_inside_published_references(tmp_path):
    with pytest.raises(ValueError, match="separate directory"):
        PUBLIC.reproduce(tmp_path, tmp_path / "results/reference")
    with pytest.raises(ValueError, match="separate directory"):
        PUBLIC.reproduce(tmp_path, tmp_path / "results/reference/nested")


def test_rejects_score_row_pairing_mismatch():
    charts = {"c": {"audio_file_id": "r", "song_id": "song_a", "split": "test"}}
    audio = {"r": ("song_a", "test")}
    rows = [dict(recording_id="r", family_id="song_b", chart_id="c", seed=1, method="two_view")]
    with pytest.raises(ValueError, match="audio-song or split mismatch"):
        PUBLIC.validate_score_identity(rows, charts, audio, "test")


def test_rejects_conflicting_public_and_legacy_song_ids():
    charts = {"c": {"audio_file_id": "r", "song_id": "song_a", "split": "test"}}
    audio = {"r": ("song_a", "test")}
    rows = [dict(recording_id="r", song_id="song_a", family_id="song_b", chart_id="c", seed=1, method="two_view")]
    with pytest.raises(ValueError, match="Conflicting song identity"):
        PUBLIC.validate_score_identity(rows, charts, audio, "test")


def test_rejects_retrieval_identity_mismatch():
    charts = {"c": {"audio_file_id": "r", "song_id": "song_a", "split": "test"}}
    audio = {"r": ("song_a", "test")}
    arrays = {"audio_ids": np.array(["r"]), "chart_ids": np.array(["c"]),
              "chart_recording_ids": np.array(["r"]), "family_ids": np.array(["song_b"])}
    with pytest.raises(ValueError, match="audio-song identity mismatch"):
        PUBLIC.validate_retrieval_identity(arrays, charts, audio, "test")


def test_numeric_comparison_rejects_incorrect_or_nonfinite_result():
    stats = PUBLIC.compare_values({"x": [.5]}, {"x": [.5], "archive": "provenance"})
    assert stats["numeric_checks"] == 1
    with pytest.raises(ValueError, match="Numerical mismatch"):
        PUBLIC.compare_values({"x": [.51]}, {"x": [.5]})
    with pytest.raises(ValueError, match="Nonfinite"):
        PUBLIC.compare_values({"x": [float("nan")]}, {"x": [.5]})
