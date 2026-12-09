"""Integrity and equal-song aggregation tests for the hand-bias extension."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_hand_bias_benchmark as runner


def candidate():
    audit = {"actual_changed_fraction": .7, "actual_changed_note_fraction": .4}
    item = {"chart_id": "c", "recording_id": "r", "family_id": "f", "variants": [
        {"condition": runner.CONDITION, "variant_id": runner.CONDITION, "audit": audit}]}
    rows = [{"split": "validation", "seed": seed, "method": method,
             **{k: item[k] for k in ("chart_id", "recording_id", "family_id")},
             "condition": runner.CONDITION, "variant_id": runner.CONDITION,
             "original_score": .2, "shuffled_score": .1, **audit}
            for seed in runner.base.SEEDS for method in runner.PROTOCOL["methods"]]
    return item, {"rows": rows, "identity_errors": [0.] * 18}


def test_resume_requires_all_seed_method_pairs():
    item, saved = candidate()
    runner.validate_scored(saved, item)
    saved["rows"][-1] = saved["rows"][0].copy()
    with pytest.raises(ValueError, match="mismatched"):
        runner.validate_scored(saved, item)


def test_resume_binds_candidate_changed_share():
    item, saved = candidate()
    saved["rows"][0]["actual_changed_note_fraction"] = .2
    with pytest.raises(ValueError, match="descriptor"):
        runner.validate_scored(saved, item)


@pytest.mark.parametrize("errors", [[0.] * 9, [float("nan")] * 18, [2e-5] * 18])
def test_identity_controls_cannot_be_missing_or_invalid(errors):
    item, saved = candidate()
    saved["identity_errors"] = errors
    with pytest.raises(ValueError, match="identity"):
        runner.validate_scored(saved, item)


def test_descriptor_average_weights_songs_equally():
    entries = []
    for rid, sid, value in [("a", "s1", 0.), ("b", "s1", 1.), ("c", "s2", 1.)]:
        audit = {key: value for key in runner.DESCRIPTORS}
        entries.append({"recording_id": rid, "family_id": sid, "variants": [{"audit": audit}]})
    summary = runner.descriptor_summary(entries)
    assert summary["candidate_left_onset_share"]["song_macro_mean"] == .75
    assert summary["candidate_left_onset_share"]["songs_with_value"] == 2


def test_no_hold_share_excludes_undefined_values():
    audit = {key: .5 for key in runner.DESCRIPTORS}
    audit["original_left_hold_duration_share"] = None
    audit["candidate_left_hold_duration_share"] = None
    summary = runner.descriptor_summary([{"recording_id": "a", "family_id": "s", "variants": [{"audit": audit}]}])
    assert summary["original_left_hold_duration_share"]["song_macro_mean"] is None
    assert summary["original_left_hold_duration_share"]["charts_with_value"] == 0


def test_unchanged_candidate_contributes_half_preference():
    item, saved = candidate()
    for row in saved["rows"]:
        row["shuffled_score"] = row["original_score"]
    summary = runner.summarize_perturbations(saved["rows"], bootstrap_samples=0)
    result = summary["splits"]["validation"]["conditions"][runner.CONDITION]
    assert result["across_seeds"]["fusion"]["pairwise_accuracy"]["mean"] == .5
    assert result["counts"]["candidates"] == 1
