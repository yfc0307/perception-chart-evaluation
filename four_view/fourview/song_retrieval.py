"""Song-level retrieval from frozen audio-file by chart score matrices.

Audio files of one song contribute equally to a single score row. All charts
of that song are relevant. Reverse retrieval averages charts within their
associated audio file, then files within song, then songs equally.
"""
from __future__ import annotations

import numpy as np


def _ids(values, name, unique=False):
    values = list(values)
    if any(value is None or not str(value) for value in values):
        raise ValueError(f"{name} must be nonempty strings")
    values = list(map(str, values))
    if unique and len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")
    return values


def song_retrieval_metrics(scores, audio_ids, chart_ids, chart_audio_ids, song_ids):
    """Return metrics, per-song outcomes and the canonically ordered matrix.

    This function performs no fitting, checkpoint selection or normalization
    after averaging. Ties use ascending chart/song ID order.
    """
    scores = np.asarray(scores, dtype=np.float64)
    audio_ids = _ids(audio_ids, "audio_ids", unique=True)
    chart_ids = _ids(chart_ids, "chart_ids", unique=True)
    chart_audio_ids = _ids(chart_audio_ids, "chart_audio_ids")
    song_ids = _ids(song_ids, "song_ids")
    if scores.shape != (len(audio_ids), len(chart_ids)) or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Scores must be a nonempty finite audio-file by chart matrix")
    if len(song_ids) != len(audio_ids) or len(chart_audio_ids) != len(chart_ids):
        raise ValueError("Identity array lengths differ")
    if set(chart_audio_ids) != set(audio_ids):
        raise ValueError("Every audio file needs charts and every chart its audio file")
    audio_song = dict(zip(audio_ids, song_ids))
    songs = sorted(set(song_ids))
    chart_order = np.argsort(np.asarray(chart_ids), kind="stable")
    chart_ids = np.asarray(chart_ids)[chart_order]
    chart_audio_ids = np.asarray(chart_audio_ids)[chart_order]
    chart_songs = np.asarray([audio_song[rid] for rid in chart_audio_ids])
    song_array = np.asarray(song_ids)
    matrix = np.stack([scores[song_array == song].mean(axis=0) for song in songs])[:, chart_order]
    relevant = np.asarray(songs)[:, None] == chart_songs[None, :]
    order = np.argsort(-matrix, axis=1, kind="stable")
    relevance = np.take_along_axis(relevant, order, axis=1)
    precision = np.cumsum(relevance, axis=1) / np.arange(1, len(chart_ids) + 1)
    ap = (precision * relevance).sum(axis=1) / relevant.sum(axis=1)
    first_rank = np.argmax(relevance, axis=1) + 1
    reverse_order = np.argsort(-matrix.T, axis=1, kind="stable")
    reverse_relevant = np.take_along_axis(relevant.T, reverse_order, axis=1)
    reverse_rank = np.argmax(reverse_relevant, axis=1) + 1
    rows = []
    for index, song in enumerate(songs):
        audio_members = sorted(rid for rid, sid in audio_song.items() if sid == song)
        forward = {"mAP": float(ap[index]), "MRR": float(1 / first_rank[index])}
        reverse = {"MRR": float(np.mean([
            (1 / reverse_rank[chart_audio_ids == rid]).mean() for rid in audio_members]))}
        # Each reverse query has one relevant song, so AP equals reciprocal rank.
        reverse["mAP"] = reverse["MRR"]
        for k in (1, 5, 10):
            forward[f"Hit@{k}"] = float(first_rank[index] <= min(k, len(chart_ids)))
            reverse[f"Hit@{k}"] = float(np.mean([
                (reverse_rank[chart_audio_ids == rid] <= min(k, len(songs))).mean()
                for rid in audio_members]))
        rows.append({"song_id": song, "audio_file_ids": audio_members,
                     "charts": int((chart_songs == song).sum()),
                     "song_to_chart": forward, "chart_to_song": reverse,
                     "Q": (forward["mAP"] + reverse["MRR"]) / 2})
    metrics = {direction: {name: float(np.mean([row[direction][name] for row in rows]))
                          for name in rows[0][direction]}
               for direction in ("song_to_chart", "chart_to_song")}
    metrics["Q"] = float(np.mean([row["Q"] for row in rows]))
    return {"counts": {"songs": len(songs), "audio_files": len(audio_ids), "charts": len(chart_ids)},
            "metrics": metrics, "per_song": rows,
            "tie_policy": "ascending canonical chart IDs and song IDs"}, {
                "scores": matrix, "song_ids": np.asarray(songs), "chart_ids": chart_ids,
                "chart_audio_file_ids": chart_audio_ids, "chart_song_ids": chart_songs}


def summarize_seeds(results):
    """Equal-seed descriptive means and sample SD, without model ensembling."""
    if len(results) < 2:
        raise ValueError("At least two seed results are required")
    def summary(values):
        values = np.asarray(values, dtype=np.float64)
        return {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                "minimum": float(values.min()), "maximum": float(values.max()), "n_seeds": len(values)}
    return {**{direction: {name: summary([result["metrics"][direction][name] for result in results])
                          for name in results[0]["metrics"][direction]}
               for direction in ("song_to_chart", "chart_to_song")},
            "Q": summary([result["metrics"]["Q"] for result in results])}
