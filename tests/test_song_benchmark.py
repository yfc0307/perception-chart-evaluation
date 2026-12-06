"""Hand-calculated song weighting and paired uncertainty checks."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "four_view"))
from fourview.song_benchmark import METHODS, summarize_perturbations, summarize_generators
from fourview.shuffle_metrics import summarize_rows


def perturbation_rows():
    observations = [("c1", "r1", "family_a", [1, -1]),
                    ("c2", "r1", "family_a", [1]),
                    ("c3", "r2", "family_a", [0]),
                    ("c4", "r3", "family_b", [-1])]
    return [dict(split="test", seed=seed, method=method, chart_id=chart,
                 recording_id=recording, family_id=song, condition="25",
                 variant_id=str(index), original_score=0., shuffled_score=-float(delta),
                 actual_changed_fraction=.25, actual_changed_note_fraction=.1)
            for seed in (1, 2, 3) for method in METHODS
            for chart, recording, song, deltas in observations
            for index, delta in enumerate(deltas)]


def entry(summary):
    return summary["splits"]["test"]["conditions"]["25"]


def test_song_weights_do_not_count_audio_copies_as_extra_songs():
    summary = entry(summarize_perturbations(perturbation_rows(), bootstrap_samples=1000))
    value = summary["per_seed"]["1"]["two_view"]["metrics"]
    # r1=.75, r2=.5 -> song a=.625. Song b=0. Equal-song mean=.3125.
    assert value["pairwise_accuracy"] == pytest.approx(.3125)
    assert value["strict_win_rate"] == pytest.approx(.1875)
    assert value["tie_rate"] == pytest.approx(.25)
    assert value["mean_score_gap"] == pytest.approx(-.375)
    assert value["mean_absolute_score_change"] == pytest.approx(.75)
    assert value["original_first_strict"] == pytest.approx(.125)
    assert value["original_first_fractional"] == pytest.approx(.25)
    assert value["random_first_chance"] == pytest.approx(23 / 48)
    assert value["actual_changed_fraction"] == .25
    assert value["actual_changed_note_fraction"] == pytest.approx(.1)
    assert summary["counts"] == dict(songs=2, audio_files=3, charts=4, candidates=5, score_rows=45)


def test_bootstrap_samples_song_means_and_preserves_method_pairs():
    summary = entry(summarize_perturbations(perturbation_rows(), bootstrap_samples=1000, bootstrap_seed=42))
    boot = summary["song_bootstrap"]
    observed = boot["per_method"]["two_view"]["pairwise_accuracy"]
    draws = np.random.default_rng(42).integers(0, 2, size=(1000, 2))
    expected = np.asarray([.625, 0.])[draws].mean(axis=1)
    assert observed == {"estimate": .3125, "lower_95": float(np.quantile(expected, .025)),
                        "upper_95": float(np.quantile(expected, .975))}
    assert boot["paired_differences_vs_two_view"]["four_view"]["pairwise_accuracy"] == {
        "estimate": 0., "lower_95": 0., "upper_95": 0.}


def test_singleton_songs_reproduce_original_metrics_and_intervals():
    rows = perturbation_rows()
    for row in rows:
        row["family_id"] = row["recording_id"]
    new = entry(summarize_perturbations(rows, bootstrap_samples=1000, bootstrap_seed=17))
    old = entry(summarize_rows(rows, bootstrap_samples=1000, bootstrap_seed=17))
    for method in METHODS:
        for key, value in old["across_seeds"][method].items():
            assert new["across_seeds"][method][key] == pytest.approx(value)
            assert new["song_bootstrap"]["per_method"][method][key] == pytest.approx(
                old["family_bootstrap"]["per_method"][method][key])


def generated_rows():
    data = [("c1", "r1", "family_a", "ranked", 1., 10),
            ("c2", "r1", "family_a", "ranked", -1., 30),
            ("c3", "r2", "family_a", "ranked", 1., 100),
            ("c4", "r3", "family_b", "ranked", -1., 200)]
    data += [(f"{src}_{rid}", rid, sid, src, 0., 40)
             for rid, sid in [("r1", "family_a"), ("r2", "family_a"), ("r3", "family_b")]
             for src in ["mug", "mapper"]]
    return [dict(seed=seed, method=method, chart_id=cid, recording_id=rid, family_id=sid,
                 source=src, score=score, note_count=notes, hold_fraction=.2, star_rating=3.5)
            for seed in (1, 2, 3) for method in METHODS for cid, rid, sid, src, score, notes in data]


def test_generated_preferences_keep_per_reference_comparisons_and_song_weights():
    summary = summarize_generators(generated_rows(), bootstrap_samples=1000)
    assert summary["across_seeds"]["two_view"]["ranked_vs_mug_preference"]["mean"] == .375
    assert summary["across_seeds"]["two_view"]["mapper_vs_mug_preference"]["mean"] == .5
    # Audio means are20,100,200. Song means are60,200, so macro is130.
    assert summary["source_descriptors"]["ranked"]["note_count"]["song_macro_mean"] == 130.
    assert summary["source_descriptors"]["ranked"]["note_count"]["songs_with_value"] == 2
    assert summary["song_bootstrap"]["two_view"]["ranked_vs_mug_preference"]["estimate"] == .375


def test_incomplete_or_duplicate_candidate_cohorts_are_rejected():
    rows = perturbation_rows()
    with pytest.raises(ValueError, match="cohorts differ"):
        summarize_perturbations(rows[:-1], bootstrap_samples=0)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_perturbations(rows + [rows[0]], bootstrap_samples=0)


def test_seed_sd_is_calculated_after_song_aggregation():
    rows = perturbation_rows()
    for row in rows:
        row["shuffled_score"] = {1: 1., 2: 0., 3: -1.}[row["seed"]]
    summary = entry(summarize_perturbations(rows, bootstrap_samples=0))
    assert summary["across_seeds"]["two_view"]["pairwise_accuracy"]["mean"] == .5
    assert summary["across_seeds"]["two_view"]["pairwise_accuracy"]["sample_sd"] == .5
