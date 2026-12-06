import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "four_view"))
from fourview.song_retrieval import song_retrieval_metrics, summarize_seeds


def test_two_audio_files_form_one_song_and_all_its_charts_are_positive():
    result, arrays = song_retrieval_metrics(
        [[.9, .8, .1], [.8, .9, .1], [.1, .1, .9]],
        ["a", "b", "c"], ["x", "y", "z"], ["a", "b", "c"], ["one", "one", "two"])
    assert result["counts"] == {"songs": 2, "audio_files": 3, "charts": 3}
    assert arrays["scores"].shape == (2, 3)
    assert result["metrics"]["song_to_chart"]["mAP"] == 1
    assert result["metrics"]["chart_to_song"]["MRR"] == 1
    np.testing.assert_allclose(arrays["scores"][0], [.85, .85, .1])


def test_reverse_averages_charts_within_files_then_files_within_song():
    # Song one: file a has two correct queries, file b has one wrong query.
    # Song RR is (1 + 1/2)/2 = .75, not chart-micro 5/6.
    result, _ = song_retrieval_metrics(
        [[.9, .9, .1, .1], [.9, .9, .1, .1], [.1, .1, .9, .9]],
        ["a", "b", "c"], ["w", "x", "y", "z"], ["a", "a", "b", "c"],
        ["one", "one", "two"])
    assert result["per_song"][0]["chart_to_song"]["MRR"] == .75
    assert result["metrics"]["chart_to_song"]["MRR"] == .875
    assert result["metrics"]["chart_to_song"]["Hit@1"] == .75


def test_reordering_input_does_not_change_tie_outcome():
    scores = np.ones((3, 3))
    args = [np.asarray(x) for x in (["a", "b", "c"], ["x", "y", "z"],
                                  ["a", "b", "c"], ["two", "one", "one"])]
    original, _ = song_retrieval_metrics(scores, *args)
    rows, cols = [2, 0, 1], [1, 2, 0]
    reordered, _ = song_retrieval_metrics(scores[np.ix_(rows, cols)],
        args[0][rows], args[1][cols], args[2][cols], args[3][rows])
    assert original == reordered


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_invalid_scores_rejected(bad):
    with pytest.raises(ValueError, match="finite"):
        song_retrieval_metrics([[bad]], ["a"], ["x"], ["a"], ["one"])


def test_missing_file_pair_rejected():
    with pytest.raises(ValueError, match="Every audio"):
        song_retrieval_metrics([[1], [0]], ["a", "b"], ["x"], ["a"], ["one", "two"])


def test_duplicate_file_id_rejected():
    with pytest.raises(ValueError, match="unique"):
        song_retrieval_metrics([[1], [0]], ["a", "a"], ["x"], ["a"], ["one", "one"])


def test_sample_sd_is_across_seed_metrics():
    first, _ = song_retrieval_metrics([[1, 0], [0, 1]], ["a", "b"], ["x", "y"], ["a", "b"], ["one", "two"])
    second, _ = song_retrieval_metrics([[0, 1], [1, 0]], ["a", "b"], ["x", "y"], ["a", "b"], ["one", "two"])
    summary = summarize_seeds([first, second])
    assert summary["Q"]["mean"] == .75
    assert summary["Q"]["sample_sd"] == pytest.approx(np.std([1, .5], ddof=1))
