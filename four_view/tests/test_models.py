"""Model contracts: independent encoders, silence, masking and all-view gradients."""
import copy

import numpy as np
import pytest
import torch

from music_chart.batching import collate_pairs
from fourview.models import FourViewModel
from fourview.losses import multi_view_loss


@pytest.fixture(autouse=True)
def _deterministic_threads():
    torch.set_num_threads(1)
    torch.manual_seed(41)


def config(**updates):
    values = dict(hidden_dim=16, embedding_dim=12, audio_feature_dim=10,
                  bar_layers=1, chart_layers=1, audio_layers=1, heads=2,
                  ff_dim=24, dropout=0., bar_microbatch_size=2,
                  score_window_layers=1, score_layers=1, score_microbatch_size=2,
                  visual_microbatch_size=2, hidden_feature_dim=7)
    values.update(updates)
    return values


def sample(number, lengths=(1, 0, 2), audio_length=4):
    rng = np.random.default_rng(number)
    total = sum(lengths)
    return dict(recording_id=f"r{number}", chart_id=f"c{number}", split_group_id=f"f{number}",
                audio_features=rng.normal(size=(audio_length, 10)).astype(np.float32),
                audio_times=np.arange(audio_length, dtype=np.float32) / 4,
                chart=dict(event_masks=rng.integers(0, 16, size=(total, 3)),
                           event_features=rng.normal(size=(total, 6)).astype(np.float32),
                           bar_offsets=np.r_[0, np.cumsum(lengths)],
                           bar_features=rng.normal(size=(len(lengths), 8)).astype(np.float32),
                           bar_hold=np.zeros((len(lengths), 2), dtype=np.int64)))


def batch():
    value = collate_pairs([sample(1), sample(2, (4, 0), 6)])
    value["bar_images"] = torch.rand(5, 3, 32, 16)
    value["score_features"] = torch.tensor([
        [[0., .2, .5, .1, 0.], [0., 2., .8, .3, 0.], [0., .1, .9, .2, 1.]],
        [[0., .4, .1, .2, 0.], [0., .3, .2, .1, 1.], [0., 0., 0., 0., 0.]],
    ])
    value["score_times"] = torch.tensor([[0.1, 5., 10.1], [1., 3., 0.]])
    value["score_mask"] = torch.tensor([[True, True, True], [True, True, False]])
    value["score_durations"] = torch.tensor([12., 7.])
    value["score_available"] = torch.tensor([True, True])
    value["hidden_features"] = torch.rand(2, 4, 7)
    value["hidden_times"] = torch.tensor([[.1, .3, .5, .7], [.1, .3, .5, .7]])
    value["hidden_mask"] = torch.tensor([[True, True, False, False], [True, True, True, True]])
    value["hidden_available"] = torch.tensor([True, True])
    return value


def test_two_view_matches_original_encoder_exactly():
    model = FourViewModel(config(views=["A", "C"])).eval()
    value = batch()
    with torch.no_grad():
        expected_a, expected_c = model.base(value)
        actual = model(value)["embeddings"]
    torch.testing.assert_close(actual["A"], expected_a, rtol=0, atol=0)
    torch.testing.assert_close(actual["C"], expected_c, rtol=0, atol=0)


def test_all_views_gradient_paths_and_checkpointing():
    model = FourViewModel(config(views=["A", "C", "V", "S", "H"], checkpoint_bars=True,
                                 structure_enabled=True, structure_dim=8)).train()
    value = batch()
    result = model(value, return_bars=True)
    assert set(result["embeddings"]) == {"A", "C", "V", "S", "H"}
    assert result["chart_bars"].shape == result["visual_bars"].shape == (5, 16)
    for vector in result["embeddings"].values():
        assert vector.shape == (2, 12)
        torch.testing.assert_close(vector.norm(dim=-1), torch.ones(2))
    loss, stats = multi_view_loss(result, model.logit_scale, value["recording_ids"], structure_weight=.01)
    assert stats["edge_count"] == 6
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    for parameter in [model.visual.cnn[0].weight, model.score.input[0].weight,
                      model.hidden.input[0].weight, model.base.event_features[0].weight]:
        assert parameter.grad.abs().sum() > 0


def test_music_encoders_do_not_read_chart_features_or_ids():
    model = FourViewModel(config(views=["A", "C", "S", "H"])).eval()
    value = batch()
    with torch.no_grad():
        expected = model.encode_music(value)
        only_music = {k: v for k, v in value.items() if k.startswith(("audio_", "score_", "hidden_"))}
        actual = model.encode_music(only_music)
    for view in expected:
        torch.testing.assert_close(expected[view], actual[view])


def test_chart_encoders_do_not_read_audio_or_score():
    model = FourViewModel(config()).eval()
    value = batch()
    with torch.no_grad():
        expected = model.encode_chart(value)
        only_chart = {k: v for k, v in value.items() if not k.startswith(("audio_", "score_", "hidden_")) and not k.endswith("ids")}
        actual = model.encode_chart(only_chart)
    for view in expected:
        torch.testing.assert_close(expected[view], actual[view])


def test_padded_score_and_hidden_values_are_ignored():
    model = FourViewModel(config(views=["A", "C", "S", "H"])).eval()
    value = batch()
    with torch.no_grad():
        expected = model.encode_music(value)
        value["score_features"][~value["score_mask"]] = float("nan")
        value["score_times"][~value["score_mask"]] = -1e20
        value["hidden_features"][~value["hidden_mask"]] = float("nan")
        value["hidden_times"][~value["hidden_mask"]] = float("nan")
        actual = model.encode_music(value)
    for view in expected:
        torch.testing.assert_close(actual[view], expected[view])


def test_empty_successful_score_differs_from_missing_score():
    model = FourViewModel(config()).eval()
    value = batch()
    value["score_mask"][:] = False
    value["score_available"][1] = False
    value["score_durations"][1] = 0
    with torch.no_grad():
        result = model(value)
    assert result["available"]["S"].tolist() == [True, False]
    torch.testing.assert_close(result["embeddings"]["S"][0].norm(), torch.tensor(1.))
    assert result["embeddings"]["S"][1].count_nonzero() == 0
    loss, stats = multi_view_loss(result, model.logit_scale, value["recording_ids"])
    assert torch.isfinite(loss)
    assert stats["edges"]["S-C"]["left"] == 1


def test_all_missing_score_skips_only_score_edges():
    model = FourViewModel(config()).eval()
    value = batch()
    value["score_available"][:] = False
    value["score_features"][:] = float("nan")
    with torch.no_grad():
        result = model(value)
    _, stats = multi_view_loss(result, model.logit_scale, value["recording_ids"])
    assert stats["edge_count"] == 2
    assert stats["edges"]["S-C"]["status"] == "missing_positive_view"


def test_score_windows_include_silence_boundary_events_and_final_partial_window():
    model = FourViewModel(config(views=["S", "C"])).eval()
    value = batch()
    seen_durations, seen_events = [], []
    original = model.score._encode_windows

    def capture(x, valid, durations):
        seen_durations.extend(durations.tolist())
        seen_events.extend(x[valid].tolist())
        return original(x, valid, durations)

    model.score._encode_windows = capture
    with torch.no_grad():
        model.encode_music(value)
    assert sorted(seen_durations) == [2., 2., 5., 5., 5.]
    assert len(seen_events) == 5
    # The note at exactly five seconds begins the next window at phase zero.
    assert any(row[0] == 0. and row[1] == 2. for row in seen_events)


def test_visual_microbatch_size_does_not_change_retrieval():
    model = FourViewModel(config()).eval()
    value = batch()
    with torch.no_grad():
        first = model.encode_chart(value)["V"]
        model.visual.microbatch_size = 1
        second = model.encode_chart(value)["V"]
    torch.testing.assert_close(first, second, atol=3e-6, rtol=3e-5)


def test_invalid_score_timing_rejected_and_unused_audio_tower_frozen():
    model = FourViewModel(config(views=["H", "C"])).eval()
    assert not model.base.audio_input[0].weight.requires_grad
    assert model.base.event_features[0].weight.requires_grad
    model = FourViewModel(config()).eval()
    value = batch()
    value["score_times"][0, 2] = 20
    with pytest.raises(ValueError, match="duration"):
        model.encode_music(value)


def test_unknown_config_is_not_silently_ignored():
    with pytest.raises(ValueError, match="Unknown"):
        FourViewModel(config(score_window_second=1))

