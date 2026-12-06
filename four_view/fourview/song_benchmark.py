"""Song-weighted summaries of unchanged, audio-paired benchmark scores.

Input rows retain the archived recording_id/family_id schema. Output uses
audio_file_id/song_id terminology. No score, candidate or checkpoint is changed.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .shuffle_metrics import METHODS, METRICS as PERTURBATION_METRICS, _validate_rows
from .generated_metrics import (
    METRICS as GENERATED_METRICS, PREFERENCES, SOURCES, _validated,
    _recording_values,
)


def song_id(legacy_id):
    value = str(legacy_id)
    return "song_" + value[len("family_"):] if value.startswith("family_") else value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n_seeds": len(values), "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "minimum": float(values.min()), "maximum": float(values.max())}


def _interval(estimate, samples):
    return {"estimate": float(estimate), "lower_95": float(np.quantile(samples, .025)),
            "upper_95": float(np.quantile(samples, .975))}


def _song_matrix(audio_ids, audio_songs, matrix):
    """Equal audio-file weighting within song, followed by equal song rows."""
    names = sorted(set(audio_songs))
    require(len(audio_ids) == len(set(audio_ids)) == len(audio_songs) == len(matrix),
            "Audio-file identities and metric matrix disagree")
    groups = [[i for i, value in enumerate(audio_songs) if value == name] for name in names]
    members = [[audio_ids[i] for i in group] for group in groups]
    return names, members, np.asarray([matrix[group].mean(axis=0) for group in groups])


def _summary(matrices, seeds, names, members, metrics, samples, bootstrap_seed):
    require(isinstance(samples, int) and samples >= 0, "Invalid bootstrap sample count")
    require(not samples or len(names) >= 2, "Song bootstrap requires at least two songs")
    expected = (len(names), len(metrics))
    require(all(value.shape == expected and np.isfinite(value).all() for value in matrices.values()),
            "Invalid song metric matrices")
    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = {}
        for method in METHODS:
            matrix = matrices[seed, method]
            per_seed[str(seed)][method] = {
                "metrics": dict(zip(metrics, map(float, matrix.mean(axis=0)))),
                "per_song": [{"song_id": name, "audio_file_ids": files,
                              **dict(zip(metrics, map(float, vector)))}
                             for name, files, vector in zip(names, members, matrix)],
            }
    averages = {method: np.mean([matrices[seed, method] for seed in seeds], axis=0) for method in METHODS}
    result = {
        "per_seed": per_seed,
        "across_seeds": {method: {metric: statistics([
            per_seed[str(seed)][method]["metrics"][metric] for seed in seeds])
            for metric in metrics} for method in METHODS},
        "paired_seed_differences_vs_two_view": {method: {metric: statistics([
            per_seed[str(seed)][method]["metrics"][metric]
            - per_seed[str(seed)]["two_view"]["metrics"][metric] for seed in seeds])
            for metric in metrics} for method in METHODS if method != "two_view"},
        "seed_averaged_song_metrics": {method: [
            {"song_id": name, "audio_file_ids": files, **dict(zip(metrics, map(float, vector)))}
            for name, files, vector in zip(names, members, average)]
            for method, average in averages.items()},
    }
    if samples:
        # A draw samples whole song rows. No file-count denominator appears here.
        draws = np.random.default_rng(bootstrap_seed).integers(0, len(names), size=(samples, len(names)))
        boot = {method: average[draws].mean(axis=1) for method, average in averages.items()}
        result["song_bootstrap"] = {
            "songs": len(names),
            "per_method": {method: {metric: _interval(average[:, col].mean(), boot[method][:, col])
                                   for col, metric in enumerate(metrics)} for method, average in averages.items()},
            "paired_differences_vs_two_view": {method: {
                metric: _interval((averages[method] - averages["two_view"])[:, col].mean(),
                                  (boot[method] - boot["two_view"])[:, col])
                for col, metric in enumerate(metrics)} for method in METHODS if method != "two_view"},
        }
    return result


def _metadata(samples, seed, tolerance):
    require(np.isfinite(tolerance) and tolerance >= 0, "Invalid tie tolerance")
    return {
        "schema_version": 1, "analysis_version": "song_level_v1", "methods": list(METHODS),
        "tie_tolerance": float(tolerance),
        "weighting": "variants within chart, charts within associated audio file, audio files within song, equal songs",
        "bootstrap": {"samples": samples, "seed": seed, "unit": "song", "interval": "paired_percentile_95",
                      "seed_handling": "average matched seed metrics within each song before resampling",
                      "draws": "same song draws for every method and metric, canonical song-ID order"},
        "notes": [
            "Songs are metadata-defined entities from the unchanged split grouping.",
            "Each chart retains its original audio-file pairing and unchanged frozen-model score.",
            "Preference rates describe score ordering, not human-rated quality or authorship accuracy.",
            "Seed sample SD and song bootstrap intervals describe different sources of variability.",
            "Intervals condition on the fixed checkpoints, candidates and evaluated seeds, without multiplicity adjustment.",
        ],
    }


def summarize_perturbations(rows, bootstrap_samples=10000, bootstrap_seed=20261206, tie_tolerance=1e-6):
    rows = _validate_rows(list(rows))
    result = _metadata(bootstrap_samples, bootstrap_seed, tie_tolerance)
    result["splits"] = {}
    for split in sorted({row["split"] for row in rows}):
        selected_split = [r for r in rows if r["split"] == split]
        seeds = sorted({r["seed"] for r in selected_split})
        output = {"seeds": seeds, "conditions": {}}
        result["splits"][split] = output
        for condition in sorted({r["condition"] for r in selected_split}):
            chosen = [r for r in selected_split if r["condition"] == condition]
            extra = [key for key in ("actual_changed_fraction", "actual_changed_note_fraction")
                     if all(key in r for r in chosen)]
            metrics = list(PERTURBATION_METRICS) + ["mean_absolute_score_change"] + extra
            matrices = {}
            reference = None
            for seed in seeds:
                for method in METHODS:
                    selected = [r for r in chosen if r["seed"] == seed and r["method"] == method]
                    charts = defaultdict(list)
                    for row in selected:
                        charts[row["chart_id"]].append(row)
                    recordings = defaultdict(list)
                    identity = {}
                    for chart_rows in charts.values():
                        delta = np.asarray([r["original_score"] - r["shuffled_score"] for r in chart_rows])
                        wins = delta > tie_tolerance
                        ties = np.abs(delta) <= tie_tolerance
                        best = not np.any(delta < -tie_tolerance)
                        vector = [np.mean(wins + .5 * ties), np.mean(wins), np.mean(ties), np.mean(delta),
                                  float(np.all(wins)), 1 / (1 + int(ties.sum())) if best else 0,
                                  1 / (len(chart_rows) + 1), np.mean(np.abs(delta))]
                        vector += [np.mean([r[key] for r in chart_rows]) for key in extra]
                        rid = chart_rows[0]["recording_id"]
                        recordings[rid].append(vector)
                        identity[rid] = song_id(chart_rows[0]["family_id"])
                    ids = sorted(recordings)
                    file_matrix = np.asarray([np.mean(recordings[rid], axis=0) for rid in ids])
                    names, members, matrix = _song_matrix(ids, [identity[rid] for rid in ids], file_matrix)
                    current = (names, members)
                    require(reference is None or reference == current, "Song cohort differs across methods or seeds")
                    reference = current
                    matrices[seed, method] = matrix
            names, members = reference
            entry = _summary(matrices, seeds, names, members, metrics, bootstrap_samples, bootstrap_seed)
            entry["counts"] = {"songs": len(names), "audio_files": sum(map(len, members)),
                               "charts": len({r["chart_id"] for r in chosen}),
                               "candidates": len(chosen) // (len(seeds) * len(METHODS)),
                               "score_rows": len(chosen)}
            output["conditions"][condition] = entry
    return result


def _source_descriptors(rows):
    # Each chart's descriptors occur once irrespective of seed and method.
    charts = {}
    fields = ("note_count", "hold_count", "hold_fraction", "note_span_seconds", "notes_per_second",
              "notes_per_audio_second", "star_rating", "first_note_seconds", "last_event_seconds",
              "audio_duration_seconds", "audio_coverage_fraction", "bars", "event_rows")
    for row in rows:
        identity = (row["recording_id"], song_id(row["family_id"]), row["source"])
        values = {key: float(row[key]) for key in fields if row.get(key) is not None}
        require(all(np.isfinite(v) for v in values.values()), "Invalid descriptor")
        require(charts.setdefault(row["chart_id"], (identity, values)) == (identity, values),
                "Chart descriptor differs across methods or seeds")
    result = {}
    for source in SOURCES:
        result[source] = {}
        for key in fields:
            files = defaultdict(list)
            songs = {}
            count = 0
            for (rid, sid, src), values in charts.values():
                if src == source and key in values:
                    files[rid].append(values[key])
                    songs[rid] = sid
                    count += 1
            if not files:
                continue
            grouped = defaultdict(list)
            for rid, values in files.items():
                grouped[songs[rid]].append(float(np.mean(values)))
            values = [float(np.mean(v)) for v in grouped.values()]
            result[source][key] = {"songs_with_value": len(values), "audio_files_with_value": len(files),
                                   "charts_with_value": count, "song_macro_mean": float(np.mean(values)),
                                   "song_median": float(np.median(values)),
                                   "song_minimum": min(values), "song_maximum": max(values)}
    return result


def summarize_generators(rows, bootstrap_samples=10000, bootstrap_seed=20261206, tie_tolerance=1e-6):
    rows, seeds, charts, identities = _validated(list(rows))
    result = _metadata(bootstrap_samples, bootstrap_seed, tie_tolerance)
    result["weighting"] = "ranked comparisons within associated audio file, audio files within song, equal songs"
    ids = sorted(identities)
    matrices = {}
    for seed in seeds:
        for method in METHODS:
            selected = [r for r in rows if r["seed"] == seed and r["method"] == method]
            file_matrix = _recording_values(selected, ids, tie_tolerance)
            names, members, matrix = _song_matrix(ids, [song_id(identities[rid]) for rid in ids], file_matrix)
            matrices[seed, method] = matrix
    summary = _summary(matrices, seeds, names, members, GENERATED_METRICS, bootstrap_samples, bootstrap_seed)
    if "song_bootstrap" in summary:
        boot = summary.pop("song_bootstrap")
        summary["song_bootstrap"] = boot["per_method"]
        summary["paired_song_preference_differences_vs_two_view"] = {
            method: {key: values[key] for key in PREFERENCES}
            for method, values in boot["paired_differences_vs_two_view"].items()}
    result.update(summary)
    result.update({"seeds": seeds, "sources": list(SOURCES),
                   "counts": {"songs": len(names), "audio_files": len(ids), "charts": len(charts),
                              "score_rows": len(rows), "charts_by_source": {
                                  source: sum(v[2] == source for v in charts.values()) for source in SOURCES}},
                   "source_descriptors": _source_descriptors(rows)})
    return result
