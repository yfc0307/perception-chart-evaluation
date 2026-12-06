"""Independent hand-calculated source preferences and paired cohort checks."""
import importlib.util
import json
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "fourview" / "generated_metrics.py"
SPEC = importlib.util.spec_from_file_location("generated_metrics", PATH)
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


def make_rows(seeds=(1, 2, 3)):
    examples = [
        ("r1", "f1", "ranked", "h1", .9, 100),
        ("r1", "f1", "ranked", "h2", .1, 300),
        ("r1", "f1", "mug", "u1", .5, 500),
        ("r1", "f1", "mapper", "m1", .7, 500),
        ("r2", "f1", "ranked", "h3", .5, 200),
        ("r2", "f1", "mug", "u2", .5, 500),
        ("r2", "f1", "mapper", "m2", .2, 500),
        ("r3", "f2", "ranked", "h4", .2, 500),
        ("r3", "f2", "mug", "u3", .6, 500),
        ("r3", "f2", "mapper", "m3", .6, 500),
    ]
    return [dict(seed=seed, method=method, recording_id=rid, family_id=family,
                 source=source, chart_id=cid, score=score, note_count=notes,
                 hold_fraction=.2, note_span_seconds=90, star_rating=3.4)
            for seed in seeds for method in metrics.METHODS
            for rid, family, source, cid, score, notes in examples]


def test_ranked_comparisons_are_averaged_before_recordings_and_not_mean_thresholded():
    summary = metrics.summarize_generated(make_rows(), bootstrap_samples=500)
    values = summary["per_seed"]["1"]["two_view"]["metrics"]
    # r1 ranked-vs-mug = .5, r2=.5, r3=0; pooling all four ranked charts gives .375.
    assert values["ranked_vs_mug_preference"] == pytest.approx(1 / 3)
    assert values["ranked_vs_mapper_preference"] == .5
    assert values["ranked_mean_score"] == pytest.approx(.4)
    assert values["mug_mean_score"] == pytest.approx(1.6 / 3)
    assert values["mapper_mean_score"] == .5
    assert values["ranked_minus_mug_score_gap"] == pytest.approx(-.4 / 3)
    assert values["ranked_minus_mapper_score_gap"] == pytest.approx(-.1)
    assert values["mapper_minus_mug_score_gap"] == pytest.approx(-.1 / 3)
    assert values["mapper_vs_mug_preference"] == .5
    r1 = summary["per_seed"]["1"]["two_view"]["per_recording"][0]
    assert r1["ranked_vs_mapper_preference"] == .5  # ranked mean .5 < mapper .7, yet one of two ranked charts wins.
    assert summary["counts"] == {"recordings": 3, "families": 2, "score_rows": 90,
                                  "charts": 10, "charts_by_source": {"ranked": 4, "mug": 3, "mapper": 3}}
    json.dumps(summary, allow_nan=False)


def test_family_bootstrap_keeps_related_recordings_models_and_seeds_paired():
    summary = metrics.summarize_generated(make_rows(), bootstrap_samples=1000, seed=42)
    value = summary["family_bootstrap"]["two_view"]["ranked_vs_mug_preference"]
    assert value["estimate"] == pytest.approx(1 / 3)
    assert value["lower_95"] == 0
    assert value["upper_95"] == .5  # f1 contributes both r1 and r2 on every draw.
    difference = summary["paired_family_preference_differences_vs_two_view"]["four_view"]["ranked_vs_mug_preference"]
    assert difference == {"estimate": 0., "lower_95": 0., "upper_95": 0.}
    assert summary["across_seeds"]["two_view"]["ranked_vs_mug_preference"]["sample_sd"] == 0


def test_ties_and_sample_sd_are_distinct_from_family_variability():
    rows = make_rows()
    for row in rows:
        row["score"] = {1: 0., 2: .5 + 1e-7, 3: 1.}[row["seed"]] if row["source"] == "ranked" else .5
    summary = metrics.summarize_generated(rows, bootstrap_samples=100, tie_tol=1e-6)
    value = summary["across_seeds"]["two_view"]["ranked_vs_mug_preference"]
    assert value["mean"] == .5
    assert value["sample_sd"] == .5
    assert value["n_seeds"] == 3
    assert summary["per_seed"]["2"]["two_view"]["metrics"]["ranked_vs_mug_tie_rate"] == 1.
    assert summary["family_bootstrap"]["two_view"]["ranked_vs_mug_preference"] == {
        "estimate": .5, "lower_95": .5, "upper_95": .5}


def test_optional_descriptors_are_counted_once_and_recording_macro_averaged():
    summary = metrics.summarize_generated(make_rows(), bootstrap_samples=0)
    descriptor = summary["source_descriptors"]["ranked"]["note_count"]
    assert descriptor["charts_with_value"] == 4
    assert descriptor["recordings_with_value"] == 3
    assert descriptor["recording_macro_mean"] == 300  # ((100+300)/2 + 200 + 500)/3
    for row in (rows := make_rows()):
        for name in metrics.DESCRIPTORS:
            row.pop(name)
    assert metrics.summarize_generated(rows, bootstrap_samples=0)["source_descriptors"] == {
        "ranked": {}, "mug": {}, "mapper": {}}


@pytest.mark.parametrize("mutation,message", [
    (lambda rows: rows.pop(), "cohorts differ"),
    (lambda rows: rows.append(dict(rows[0])), "Duplicate"),
    (lambda rows: rows[0].update(score=float('nan')), "Nonfinite"),
    (lambda rows: rows[0].update(family_id='other'), "family differs|identity"),
    (lambda rows: rows[0].update(source='mapper'), "identity"),
    (lambda rows: rows[0].update(note_count=101), "descriptors differ"),
    (lambda rows: rows[0].update(hold_fraction=1.1), "hold_fraction"),
])
def test_bad_or_unmatched_cohorts_fail(mutation, message):
    rows = make_rows()
    mutation(rows)
    with pytest.raises(ValueError, match=message):
        metrics.summarize_generated(rows, bootstrap_samples=0)


def test_missing_generator_for_one_recording_is_rejected_even_if_all_models_agree():
    rows = [r for r in make_rows() if r["chart_id"] != "m3"]
    with pytest.raises(ValueError, match="Every recording requires"):
        metrics.summarize_generated(rows, bootstrap_samples=0)


def test_multiple_selected_generator_charts_are_rejected():
    rows = make_rows()
    rows.extend([{**row, "chart_id": "extra_mug_r1"} for row in list(rows) if row["chart_id"] == "u1"])
    with pytest.raises(ValueError, match="Exactly one selected mug"):
        metrics.summarize_generated(rows, bootstrap_samples=0)


def test_single_family_requires_diagnostic_mode_and_single_seed_sd_is_undefined():
    rows = make_rows(seeds=(1,))
    for row in rows:
        row["family_id"] = "one"
    with pytest.raises(ValueError, match="at least two song families"):
        metrics.summarize_generated(rows, bootstrap_samples=100)
    summary = metrics.summarize_generated(rows, bootstrap_samples=0)
    assert "family_bootstrap" not in summary
    assert summary["across_seeds"]["two_view"]["ranked_vs_mug_preference"]["sample_sd"] is None


def test_report_and_plot_use_preference_not_quality_accuracy(tmp_path):
    summary = metrics.summarize_generated(make_rows(), bootstrap_samples=100)
    report = tmp_path / "source_comparison.md"
    metrics.write_generated_report(summary, report)
    text = report.read_text(encoding="utf-8")
    assert "not chart-quality accuracy" in text
    assert "33.33" in text
    assert "4 ranked references" in text
    paths = metrics.plot_generated_summary(summary, tmp_path / "preferences")
    assert len(paths) == 1
    assert Path(paths[0]).suffix == ".png"
    assert Path(paths[0]).stat().st_size > 1000
