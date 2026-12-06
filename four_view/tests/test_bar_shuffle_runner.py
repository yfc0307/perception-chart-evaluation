"""Guards preventing stale candidates or a changed protocol reaching test."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/run_bar_shuffle_benchmark.py"
spec = importlib.util.spec_from_file_location("bar_shuffle_runner", PATH)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_fusion_keeps_mean_vectors_unnormalized():
    music = {"A": np.array([1., 0.]), "S": np.array([0., 1.])}
    chart = {"C": np.array([1., 0.]), "V": np.array([0., 1.])}
    result = runner.score_views(music, chart)
    assert result == {"direct": 1., "fusion": .5}
    assert runner.score_views({"A": music["A"]}, {"C": chart["C"]}) == {"direct": 1.}


def test_test_gate_requires_same_validation_and_implementation(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "implementation_hashes", lambda: {"code": "one"})
    report = tmp_path / "validation/evaluation.json"
    verification = {"status": "passed", "checkpoint_provenance": {}}
    for name in ("scores", "summary", "candidates"):
        path = tmp_path / "validation" / f"{name}.json"
        runner.atomic_json(path, {})
        verification[f"{name}_sha256"] = runner.sha256_file(path)
    runner.atomic_json(report, verification)
    gate = {"protocol": runner.PROTOCOL, "implementation_sha256": {"code": "one"},
            "validation_evaluation_sha256": runner.sha256_file(report)}
    runner.atomic_json(tmp_path / "protocol_frozen.json", gate)
    assert runner.check_test_gate(tmp_path) == gate
    monkeypatch.setattr(runner, "implementation_hashes", lambda: {"code": "two"})
    with pytest.raises(ValueError, match="Frozen protocol/code differs"):
        runner.check_test_gate(tmp_path)
    monkeypatch.setattr(runner, "implementation_hashes", lambda: {"code": "one"})
    runner.atomic_json(report, {"status": "failed"})
    with pytest.raises(ValueError, match="Validation verification changed"):
        runner.check_test_gate(tmp_path)


def test_candidate_verification_detects_mutated_source_and_candidate(tmp_path):
    source, original, variant = [tmp_path / name for name in ("source.npz", "original.npz", "variant.npz")]
    for path in (source, original, variant):
        runner.save_npz(path, notes=np.zeros((1, 4)))
    runner.save_npz(variant, notes=np.ones((1, 4)))
    manifest = {"protocol": runner.PROTOCOL, "split": "validation",
        "transformation_sha256": runner.sha256_file(runner.ROOT / "fourview/bar_shuffle.py"),
        "inputs_sha256": {str(source): runner.sha256_file(source)},
        "charts": [{"original": str(original), "original_sha256": runner.sha256_file(original),
                    "variants": [{"path": str(variant), "condition": "25", "sha256": runner.sha256_file(variant)}]}]}
    runner.atomic_json(tmp_path / "validation/candidates.json", manifest)
    runner.verify_candidates(tmp_path, "validation")
    original_bytes = source.read_bytes()
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source input changed"):
        runner.verify_candidates(tmp_path, "validation")
    source.write_bytes(original_bytes)
    variant.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Shuffled candidate changed"):
        runner.verify_candidates(tmp_path, "validation")


def test_cached_identity_failure_is_not_hidden_by_resume():
    item = {"chart_id": "c", "recording_id": "r", "family_id": "f", "variants": []}
    controls = {f"{m}_{s}": 0.0 for m in runner.PROTOCOL["methods"] for s in runner.SEEDS}
    saved = {"rows": [], "identity_absolute_score_errors": controls}
    runner.validate_chart_result(saved, item)
    controls[next(iter(controls))] = 0.1
    with pytest.raises(ValueError, match="Cached identity control failed"):
        runner.validate_chart_result(saved, item)


def test_canonical_equality_ignores_order_and_subnanosecond_noise():
    notes = np.array([[100., -1., 0., 0.], [100., -1., 1., 0.]])
    altered = notes[::-1].copy()
    altered[:, 0] += 1e-8
    assert runner.canonical_note_key(notes) == runner.canonical_note_key(altered)
    altered[0, 0] += .01
    assert runner.canonical_note_key(notes) != runner.canonical_note_key(altered)
