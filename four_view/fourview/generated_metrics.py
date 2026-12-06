"""Frozen-model source comparisons, without assigning chart-quality labels.

Ranked charts are community-reviewed references, not a binary quality ground
truth. All methods and training seeds use the same recording/chart cohort.
Statistics average ranked references within each recording before averaging
recordings. Family bootstrap resamples paired, seed-averaged recording values.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np


METHODS = ("two_view", "four_view", "fusion")
SOURCES = ("ranked", "mug", "mapper")
DESCRIPTORS = ("note_count", "hold_fraction", "note_span_seconds", "star_rating")
PREFERENCES = ("ranked_vs_mug_preference", "ranked_vs_mapper_preference", "mapper_vs_mug_preference")
METRICS = (
    "ranked_mean_score", "mug_mean_score", "mapper_mean_score",
    "ranked_vs_mug_preference", "ranked_vs_mapper_preference",
    "ranked_minus_mug_score_gap", "ranked_minus_mapper_score_gap",
    "mapper_vs_mug_preference", "mapper_minus_mug_score_gap",
    "ranked_vs_mug_tie_rate", "ranked_vs_mapper_tie_rate", "mapper_vs_mug_tie_rate",
)
REQUIRED = ("seed", "method", "recording_id", "family_id", "chart_id", "source", "score")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _validated(rows):
    require(bool(rows), "At least one score row is required")
    clean, seen, charts, recordings, cohorts = [], set(), {}, {}, defaultdict(set)
    for index, source in enumerate(rows):
        require(all(name in source for name in REQUIRED), f"Missing required fields at row {index}")
        row = dict(source)
        for name in ("method", "recording_id", "family_id", "chart_id", "source"):
            require(row[name] is not None and str(row[name]) != "", f"Empty {name} at row {index}")
            row[name] = str(row[name])
        require(row["method"] in METHODS, f"Unknown method: {row['method']}")
        require(row["source"] in SOURCES, f"Unknown source: {row['source']}")
        require(isinstance(row["seed"], (int, np.integer)) and not isinstance(row["seed"], bool), "seed must be an integer")
        row["seed"] = int(row["seed"])
        row["score"] = float(row["score"])
        require(np.isfinite(row["score"]), "Nonfinite chart score")
        for name in DESCRIPTORS:
            value = row.get(name)
            if value is not None:
                value = float(value)
                require(np.isfinite(value) and value >= 0, f"Invalid {name}")
                if name == "hold_fraction":
                    require(value <= 1, "hold_fraction must lie in [0,1]")
                if name == "note_count":
                    require(value.is_integer(), "note_count must be an integer")
                row[name] = value
        identity = (row["recording_id"], row["family_id"], row["source"],
                    tuple(row.get(name) for name in DESCRIPTORS))
        require(charts.setdefault(row["chart_id"], identity) == identity,
                "Chart identity, source or descriptors differ across methods/seeds")
        require(recordings.setdefault(row["recording_id"], row["family_id"]) == row["family_id"],
                "Recording family differs across chart rows")
        key = (row["seed"], row["method"], row["chart_id"])
        require(key not in seen, "Duplicate chart score row")
        seen.add(key)
        cohorts[row["seed"], row["method"]].add(row["chart_id"])
        clean.append(row)
    seeds = sorted({row["seed"] for row in clean})
    reference = set(charts)
    for seed in seeds:
        for method in METHODS:
            require(cohorts[seed, method] == reference,
                    f"Chart cohorts differ or a method is missing: {seed}/{method}")
    grouped_sources = defaultdict(lambda: defaultdict(list))
    for cid, (rid, family, source, descriptors) in charts.items():
        grouped_sources[rid][source].append(cid)
    for rid, sources in grouped_sources.items():
        require(set(sources) == set(SOURCES), f"Every recording requires ranked, mug and mapper charts: {rid}")
        require(len(sources["ranked"]) >= 1, f"No ranked reference for recording {rid}")
        for source in ("mug", "mapper"):
            require(len(sources[source]) == 1,
                    f"Exactly one selected {source} chart per recording is required: {rid}")
    return clean, seeds, charts, recordings


def _describe(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n_seeds": len(values), "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "minimum": float(values.min()), "maximum": float(values.max())}


def _preference(differences, tolerance):
    differences = np.asarray(differences, dtype=np.float64)
    ties = np.abs(differences) <= tolerance
    return float(np.mean((differences > tolerance) + .5 * ties)), float(ties.mean())


def _recording_values(rows, ids, tolerance):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["recording_id"]][row["source"]].append(row["score"])
    output = []
    for rid in ids:
        source = {name: np.asarray(groups[rid][name], dtype=np.float64) for name in SOURCES}
        means = {name: float(values.mean()) for name, values in source.items()}
        ranked_mug, tie_mug = _preference(source["ranked"] - means["mug"], tolerance)
        ranked_mapper, tie_mapper = _preference(source["ranked"] - means["mapper"], tolerance)
        mapper_mug, tie_generators = _preference([means["mapper"] - means["mug"]], tolerance)
        output.append([means["ranked"], means["mug"], means["mapper"], ranked_mug, ranked_mapper,
                       means["ranked"] - means["mug"], means["ranked"] - means["mapper"],
                       mapper_mug, means["mapper"] - means["mug"], tie_mug, tie_mapper, tie_generators])
    return np.asarray(output, dtype=np.float64)


def _interval(point, samples):
    return {"estimate": float(point), "lower_95": float(np.quantile(samples, .025)),
            "upper_95": float(np.quantile(samples, .975))}


def _descriptors(charts):
    # Metadata is chart-specific and counted once, not once per model/seed.
    grouped = defaultdict(lambda: defaultdict(list))
    for rid, family, source, values in charts.values():
        for name, value in zip(DESCRIPTORS, values):
            if value is not None:
                grouped[source, name][rid].append(value)
    result = {}
    for source in SOURCES:
        result[source] = {}
        for name in DESCRIPTORS:
            recordings = grouped[source, name]
            if not recordings:
                continue
            values = [float(np.mean(v)) for v in recordings.values()]
            result[source][name] = {
                "recordings_with_value": len(values),
                "charts_with_value": sum(len(v) for v in recordings.values()),
                "recording_macro_mean": float(np.mean(values)),
                "recording_median": float(np.median(values)),
                "recording_minimum": min(values), "recording_maximum": max(values),
            }
    return result


def summarize_generated(rows, bootstrap_samples=10000, seed=20261206, tie_tol=1e-6):
    """Compare sources within each model; no source is a quality target label.

    Per-recording ranked preference averages the outcome for every ranked chart
    against the selected generator chart. It is *not* the preference of the
    ranked mean score, which can give different results with multiple references.
    All intervals condition on the evaluated checkpoints and selected charts.
    """
    require(isinstance(bootstrap_samples, int) and bootstrap_samples >= 0,
            "bootstrap_samples must be a nonnegative integer")
    require(np.isfinite(tie_tol) and tie_tol >= 0, "Invalid tie tolerance")
    rows, seeds, charts, recording_families = _validated(list(rows))
    ids = sorted(recording_families)
    families = [recording_families[rid] for rid in ids]
    counts = {"recordings": len(ids), "families": len(set(families)), "score_rows": len(rows),
              "charts": len(charts), "charts_by_source": {source: sum(v[2] == source for v in charts.values()) for source in SOURCES}}
    result = {
        "schema_version": 1, "methods": list(METHODS), "sources": list(SOURCES), "seeds": seeds,
        "counts": counts, "tie_tolerance": float(tie_tol),
        "weighting": "ranked chart comparisons within recording, then equal recordings; matched seeds equally weighted",
        "bootstrap": {"samples": bootstrap_samples, "seed": seed, "unit": "song_family",
                      "interval_method": "paired_percentile_95",
                      "seed_handling": "average seed-specific metrics within each recording before resampling"},
        "per_seed": {}, "across_seeds": {}, "seed_averaged_recording_metrics": {},
        "source_descriptors": _descriptors(charts),
        "notes": [
            "Source provenance is not a ground-truth chart-quality label; preferences are model behavior, not accuracy.",
            "A ranked-reference preference compares each ranked chart with the selected generated chart, then averages within recording.",
            "Raw scores and score gaps are interpreted within each model; their scales are not calibrated across models.",
            "Seed sample SD and family-bootstrap intervals describe different sources of variability.",
            "Bootstrap intervals condition on the frozen checkpoints and selected candidates; training seeds are not independent extra recordings.",
            "Optional source descriptors are descriptive and do not establish matched difficulty or human-rated quality.",
        ],
    }
    matrices = {}
    for model_seed in seeds:
        result["per_seed"][str(model_seed)] = {}
        for method in METHODS:
            selected = [r for r in rows if r["seed"] == model_seed and r["method"] == method]
            matrix = _recording_values(selected, ids, tie_tol)
            matrices[model_seed, method] = matrix
            result["per_seed"][str(model_seed)][method] = {
                "metrics": dict(zip(METRICS, map(float, matrix.mean(axis=0)))),
                "per_recording": [{"recording_id": rid, "family_id": family,
                                   **dict(zip(METRICS, map(float, vector)))}
                                  for rid, family, vector in zip(ids, families, matrix)],
            }
    averages = {method: np.mean([matrices[model_seed, method] for model_seed in seeds], axis=0) for method in METHODS}
    for method in METHODS:
        result["across_seeds"][method] = {
            metric: _describe([result["per_seed"][str(model_seed)][method]["metrics"][metric] for model_seed in seeds])
            for metric in METRICS}
        result["seed_averaged_recording_metrics"][method] = [
            {"recording_id": rid, "family_id": family, **dict(zip(METRICS, map(float, vector)))}
            for rid, family, vector in zip(ids, families, averages[method])]
    result["paired_seed_preference_differences_vs_two_view"] = {
        method: {metric: _describe([
            result["per_seed"][str(model_seed)][method]["metrics"][metric]
            - result["per_seed"][str(model_seed)]["two_view"]["metrics"][metric]
            for model_seed in seeds]) for metric in PREFERENCES}
        for method in METHODS if method != "two_view"}
    if bootstrap_samples:
        names = sorted(set(families))
        require(len(names) >= 2, "Family bootstrap requires at least two song families")
        indices = [np.flatnonzero(np.asarray(families) == family) for family in names]
        sizes = np.asarray([len(group) for group in indices])
        draws = np.random.default_rng(seed).integers(0, len(names), size=(bootstrap_samples, len(names)))
        denominators = sizes[draws].sum(axis=1, keepdims=True)
        sampled = {}
        for method, average in averages.items():
            sums = np.asarray([average[group].sum(axis=0) for group in indices])
            sampled[method] = sums[draws].sum(axis=1) / denominators
        result["family_bootstrap"] = {
            method: {metric: _interval(averages[method][:, col].mean(), sampled[method][:, col])
                     for col, metric in enumerate(METRICS)} for method in METHODS}
        result["paired_family_preference_differences_vs_two_view"] = {
            method: {metric: _interval(
                (averages[method] - averages["two_view"])[:, METRICS.index(metric)].mean(),
                (sampled[method] - sampled["two_view"])[:, METRICS.index(metric)]) for metric in PREFERENCES}
            for method in METHODS if method != "two_view"}
    return result


def write_generated_report(summary, path):
    """Write a source-comparison report with percentages used only for rates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = summary["counts"]
    lines = ["# Frozen-model comparison of ranked and generated charts", "",
             "These are model score preferences, not chart-quality accuracy measurements. "
             "Ranked, MUG and Mapper identify the source of each chart.", "",
             f"Cohort: {count['recordings']} recordings in {count['families']} song families; "
             f"{count['charts_by_source']['ranked']} ranked references, {count['charts_by_source']['mug']} MUG charts "
             f"and {count['charts_by_source']['mapper']} Mapper charts; {len(summary['seeds'])} frozen training seeds.", "",
             "Ranked-reference comparisons average all ranked chart preferences within a recording, then weight recordings equally. "
             "Mean ± sample SD describes training-seed variability. Ties receive half credit. A 50% preference means no net preference, not 50% quality.", "",
             "| Method | Ranked > MUG (%) | Ranked > Mapper (%) | Mapper > MUG (%) |", "|---|---:|---:|---:|"]
    for method in METHODS:
        cells = []
        for metric in PREFERENCES:
            value = summary["across_seeds"][method][metric]
            cells.append(f"{100*value['mean']:.2f}" + (f" ± {100*value['sample_sd']:.2f}" if value['sample_sd'] is not None else ""))
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines += ["", "## Family-bootstrap preference intervals", "",
              "Intervals resample song families after averaging the matched training seeds within each recording.", "",
              "| Method | Comparison | Preference (%) | 95% interval (%) |", "|---|---|---:|---:|"]
    labels = {"ranked_vs_mug_preference": "Ranked > MUG", "ranked_vs_mapper_preference": "Ranked > Mapper",
              "mapper_vs_mug_preference": "Mapper > MUG"}
    for method in METHODS:
        for metric in PREFERENCES:
            value = summary.get("family_bootstrap", {}).get(method, {}).get(metric)
            if value:
                lines.append(f"| {method} | {labels[metric]} | {100*value['estimate']:.2f} | "
                             f"[{100*value['lower_95']:.2f}, {100*value['upper_95']:.2f}] |")
    lines += ["", "## Scores within each model", "",
              "Each source mean first averages charts within recordings. Raw score magnitudes should not be compared across different models.", "",
              "| Method | Ranked mean | MUG mean | Mapper mean | Mapper minus MUG |", "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        values = summary["across_seeds"][method]
        cells = [f"{values[name]['mean']:.6f}" for name in
                 ("ranked_mean_score", "mug_mean_score", "mapper_mean_score", "mapper_minus_mug_score_gap")]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines += ["", "## Interpretation", ""] + [f"- {note}" for note in summary["notes"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_generated_summary(summary, stem):
    """Save one PNG preference figure; uncertainty is family-based, not seed SD."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colours = {"two_view": "#2878B5", "four_view": "#E08B27", "fusion": "#7C4DA5"}
    x = np.arange(len(PREFERENCES), dtype=float)
    for offset, method in zip((-.16, 0, .16), METHODS):
        means = np.asarray([summary["across_seeds"][method][metric]["mean"] for metric in PREFERENCES]) * 100
        intervals = [summary.get("family_bootstrap", {}).get(method, {}).get(metric) for metric in PREFERENCES]
        if all(intervals):
            lower = np.asarray([value["lower_95"] for value in intervals]) * 100
            upper = np.asarray([value["upper_95"] for value in intervals]) * 100
            ax.vlines(x + offset, lower, upper, color=colours[method], linewidth=1.7)
            ax.plot(x + offset, lower, "_", color=colours[method])
            ax.plot(x + offset, upper, "_", color=colours[method])
        ax.plot(x + offset, means, "o", color=colours[method], label=method.replace("_", " "))
    ax.axhline(50, color="0.55", linestyle="--", linewidth=1)
    ax.set(xticks=x, xticklabels=("Ranked > MUG", "Ranked > Mapper", "Mapper > MUG"),
           ylabel="Model preference (%)", ylim=(0, 100),
           title="Frozen-model preferences across chart sources")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, loc="best")
    fig.text(.5, .02, "Means across training seeds; bars: paired song-family bootstrap 95% intervals.\n"
             "Dashed line: 50% equal-preference reference. Source is not a quality label.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, 1))
    path = Path(stem).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [str(path)]
