"""Hand-calculated paired benchmark statistics and cohort-integrity checks."""
import importlib.util
import json
from pathlib import Path

import pytest


MODULE = Path(__file__).resolve().parents[1] / "fourview" / "shuffle_metrics.py"
SPEC = importlib.util.spec_from_file_location("shuffle_metrics", MODULE)
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


def make_rows(seeds=(1, 2, 3)):
    observations = [("c1", "r1", "f1", [1, -1]),
                    ("c2", "r1", "f1", [1]),
                    ("c3", "r2", "f1", [0]),
                    ("c4", "r3", "f2", [-1])]
    return [dict(split="validation", seed=seed, method=method, chart_id=chart,
                 recording_id=recording, family_id=family, condition="25",
                 variant_id=str(index), original_score=0., shuffled_score=-float(delta),
                 actual_changed_fraction=.25)
            for seed in seeds for method in metrics.METHODS
            for chart, recording, family, deltas in observations
            for index, delta in enumerate(deltas)]


def entry(summary):
    return summary["splits"]["validation"]["conditions"]["25"]


def test_hierarchical_weighting_and_tied_first_are_hand_calculated():
    report = metrics.summarize_rows(make_rows(), bootstrap_samples=500)
    observed = entry(report)["per_seed"]["1"]["two_view"]
    # c1=.5,c2=1 -> r1=.75; r2=.5; r3=0. Neither row pooling nor chart pooling.
    assert observed["metrics"]["pairwise_accuracy"] == pytest.approx(5 / 12)
    assert observed["metrics"]["strict_win_rate"] == pytest.approx(.25)
    assert observed["metrics"]["tie_rate"] == pytest.approx(1 / 3)
    assert observed["metrics"]["mean_score_gap"] == pytest.approx(-1 / 6)
    assert observed["metrics"]["original_first_strict"] == pytest.approx(1 / 6)
    assert observed["metrics"]["original_first_fractional"] == pytest.approx(1 / 3)
    assert observed["metrics"]["random_first_chance"] == pytest.approx(17 / 36)
    assert (observed["comparisons"], observed["charts"], observed["recordings"], observed["families"]) == (5, 4, 3, 2)
    assert observed["metrics"]["actual_changed_fraction"] == .25
    json.dumps(report, allow_nan=False)


def test_family_bootstrap_keeps_models_seeds_and_multi_recording_families_paired():
    report = entry(metrics.summarize_rows(make_rows(), bootstrap_samples=1000, bootstrap_seed=42))
    boot = report["family_bootstrap"]
    assert boot["families"] == 2
    interval = boot["per_method"]["two_view"]["pairwise_accuracy"]
    assert interval["estimate"] == pytest.approx(5 / 12)
    # Drawing f1 twice keeps r1 and r2 together; their mean is .625.
    assert interval["lower_95"] == 0
    assert interval["upper_95"] == .625
    difference = boot["paired_differences_vs_two_view"]["four_view"]["pairwise_accuracy"]
    assert difference == {"estimate": 0., "lower_95": 0., "upper_95": 0.}
    assert report["across_seeds"]["two_view"]["pairwise_accuracy"]["sample_sd"] == 0


def test_seed_sample_sd_is_separate_from_family_uncertainty():
    rows = make_rows()
    for row in rows:
        row["shuffled_score"] = {1: 1., 2: 0., 3: -1.}[row["seed"]]
    observed = entry(metrics.summarize_rows(rows, bootstrap_samples=100))["across_seeds"]["two_view"]["pairwise_accuracy"]
    assert observed["mean"] == .5
    assert observed["sample_sd"] == .5
    assert observed["n_seeds"] == 3


def test_tolerance_defines_near_ties_without_fitting_a_threshold():
    rows = make_rows(seeds=(1,))
    for row in rows:
        row["shuffled_score"] = 1e-7
    report = entry(metrics.summarize_rows(rows, bootstrap_samples=0, tie_tolerance=1e-6))
    observed = report["per_seed"]["1"]["two_view"]["metrics"]
    assert observed["pairwise_accuracy"] == .5
    assert observed["tie_rate"] == 1.
    assert observed["original_first_strict"] == 0.
    assert observed["original_first_fractional"] == pytest.approx(observed["random_first_chance"])
    assert report["across_seeds"]["two_view"]["pairwise_accuracy"]["sample_sd"] is None


@pytest.mark.parametrize("mutation,message", [
    (lambda rows: rows.append(dict(rows[0])), "Duplicate"),
    (lambda rows: rows.pop(), "cohorts differ"),
    (lambda rows: rows[0].update(shuffled_score=float('nan')), "Nonfinite"),
    (lambda rows: rows[0].update(original_score=.2), "Original score"),
    (lambda rows: rows[0].update(actual_changed_fraction=.6), "strength differs"),
    (lambda rows: rows[0].update(family_id='different'), "identity"),
])
def test_invalid_or_unpaired_score_rows_are_rejected(mutation, message):
    rows = make_rows()
    mutation(rows)
    with pytest.raises(ValueError, match=message):
        metrics.summarize_rows(rows, bootstrap_samples=0)


def test_bootstrap_requires_independent_families_but_diagnostic_mode_is_allowed():
    rows = make_rows()
    for row in rows:
        row["family_id"] = "one_family"
    with pytest.raises(ValueError, match="at least two families"):
        metrics.summarize_rows(rows, bootstrap_samples=100)
    assert "family_bootstrap" not in entry(metrics.summarize_rows(rows, bootstrap_samples=0))


def test_report_and_plot_are_standalone_artifacts(tmp_path):
    summary = metrics.summarize_rows(make_rows(), bootstrap_samples=100)
    report_path = tmp_path / "summary.md"
    metrics.write_report(summary, report_path)
    assert "41.67" in report_path.read_text(encoding="utf-8")
    assert "percentage points" in report_path.read_text(encoding="utf-8")
    outputs = metrics.plot_summary(summary, tmp_path / "plot")
    assert len(outputs) == 2
    assert all(Path(path).stat().st_size > 1000 for path in outputs)


def test_numeric_severity_conditions_are_ordered_by_strength():
    rows = []
    for condition in ("100", "25", "50"):
        rows.extend([{**row, "condition": condition} for row in make_rows()])
    summary = metrics.summarize_rows(rows, bootstrap_samples=0)
    assert list(summary["splits"]["validation"]["conditions"]) == ["25", "50", "100"]
