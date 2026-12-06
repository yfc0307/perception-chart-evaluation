"""Paired, recording-macro evaluation of a fixed bar-shuffle candidate set.

All variants of a chart are dependent observations. Metrics average variants
within charts, charts within recordings, then recordings equally. Confidence
intervals resample song families, keeping every model and training seed paired.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np


METHODS = ("two_view", "four_view", "fusion")
METRICS = ("pairwise_accuracy", "strict_win_rate", "tie_rate", "mean_score_gap",
           "original_first_strict", "original_first_fractional", "random_first_chance")
REQUIRED = ("split", "seed", "method", "chart_id", "recording_id", "family_id",
            "condition", "variant_id", "original_score", "shuffled_score")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _condition_key(value):
    try:
        number = float(value.rstrip("%"))
    except ValueError:
        return (1, value)
    return (0, number) if np.isfinite(number) else (1, value)


def _validate_rows(rows):
    _require(bool(rows), "At least one scored comparison is required")
    clean, seen, chart_identity, recording_identity, originals, fractions = [], set(), {}, {}, {}, {}
    for index, source in enumerate(rows):
        _require(all(key in source for key in REQUIRED), f"Missing score-row fields at row {index}")
        row = dict(source)
        for key in ("split", "method", "chart_id", "recording_id", "family_id", "condition", "variant_id"):
            _require(source[key] is not None and str(source[key]) != "", f"Empty {key} at row {index}")
            row[key] = str(source[key])
        _require(row["method"] in METHODS, f"Unknown method: {row['method']}")
        _require(isinstance(row["seed"], (int, np.integer)) and not isinstance(row["seed"], bool), "seed must be an integer")
        row["seed"] = int(row["seed"])
        for key in ("original_score", "shuffled_score"):
            row[key] = float(row[key])
            _require(np.isfinite(row[key]), f"Nonfinite {key} at row {index}")
        identity = (row["split"], row["recording_id"], row["family_id"])
        previous = chart_identity.setdefault(row["chart_id"], identity)
        _require(previous == identity, "Chart identity or split changed across rows")
        previous = recording_identity.setdefault(row["recording_id"], (row["split"], row["family_id"]))
        _require(previous == (row["split"], row["family_id"]), "Recording family or split changed across rows")
        key = tuple(row[k] for k in ("split", "seed", "method", "chart_id", "condition", "variant_id"))
        _require(key not in seen, f"Duplicate scored candidate: {key}")
        seen.add(key)
        original_key = tuple(row[k] for k in ("split", "seed", "method", "chart_id"))
        previous = originals.setdefault(original_key, row["original_score"])
        _require(previous == row["original_score"], "Original score must be reused unchanged across its variants")
        if "actual_changed_fraction" in row:
            value = float(row["actual_changed_fraction"])
            _require(np.isfinite(value) and 0 <= value <= 1, "actual_changed_fraction must lie in [0,1]")
            row["actual_changed_fraction"] = value
            candidate = tuple(row[k] for k in ("split", "chart_id", "condition", "variant_id"))
            _require(fractions.setdefault(candidate, value) == value, "Candidate corruption strength differs across models/seeds")
        clean.append(row)
    family_splits = defaultdict(set)
    for split, family in recording_identity.values():
        family_splits[family].add(split)
    _require(all(len(splits) == 1 for splits in family_splits.values()), "A song family crosses evaluated splits")
    # Identical complete candidate cohorts are required across every seed/method.
    for split in sorted({row["split"] for row in clean}):
        selected = [row for row in clean if row["split"] == split]
        seeds = sorted({row["seed"] for row in selected})
        cohorts = defaultdict(set)
        for row in selected:
            cohorts[row["seed"], row["method"]].add(tuple(row[k] for k in
                ("chart_id", "recording_id", "family_id", "condition", "variant_id")))
        reference = next(iter(cohorts.values()))
        for seed in seeds:
            for method in METHODS:
                _require(cohorts[seed, method] == reference,
                         f"Candidate cohorts differ or a method is missing: {split}/{seed}/{method}")
    return clean


def _statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n_seeds": len(values), "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "minimum": float(values.min()), "maximum": float(values.max())}


def _recording_metrics(rows, tolerance):
    charts = defaultdict(list)
    for row in rows:
        charts[row["chart_id"]].append(row)
    recordings = defaultdict(list)
    actual_present = all("actual_changed_fraction" in row for row in rows)
    names = METRICS + (("actual_changed_fraction",) if actual_present else ())
    for chart_rows in charts.values():
        delta = np.asarray([r["original_score"] - r["shuffled_score"] for r in chart_rows])
        wins, ties = delta > tolerance, np.abs(delta) <= tolerance
        best = not np.any(delta < -tolerance)
        vector = [np.mean(wins + .5 * ties), np.mean(wins), np.mean(ties), np.mean(delta),
                  float(np.all(wins)), 1.0 / (1 + int(ties.sum())) if best else 0.0,
                  1.0 / (len(chart_rows) + 1)]
        if actual_present:
            vector.append(np.mean([r["actual_changed_fraction"] for r in chart_rows]))
        recordings[chart_rows[0]["recording_id"]].append(vector)
    ids = sorted(recordings)
    matrix = np.asarray([np.mean(recordings[rid], axis=0) for rid in ids], dtype=np.float64)
    families = {row["recording_id"]: row["family_id"] for row in rows}
    return ids, [families[rid] for rid in ids], names, matrix


def _interval(estimate, samples):
    return {"estimate": float(estimate), "lower_95": float(np.quantile(samples, .025)),
            "upper_95": float(np.quantile(samples, .975))}


def summarize_rows(rows, bootstrap_samples=10000, bootstrap_seed=20261206, tie_tolerance=1e-6):
    """Summarize the complete, identical candidate cohort of all three methods.

    The tolerance defines ties in the method's raw cosine/fusion score units.
    Bootstrap intervals are conditional on the frozen models, fixed candidates
    and evaluated seeds; they do not estimate variation over new training seeds.
    Use bootstrap_samples=0 for a diagnostic cohort containing fewer than two
    families. No threshold is fitted and no test example is removed by score.
    """
    _require(isinstance(bootstrap_samples, int) and bootstrap_samples >= 0,
             "bootstrap_samples must be a nonnegative integer")
    _require(np.isfinite(tie_tolerance) and tie_tolerance >= 0, "Invalid tie tolerance")
    rows = _validate_rows(list(rows))
    result = {"schema_version": 1, "methods": list(METHODS), "tie_tolerance": float(tie_tolerance),
              "weighting": "variants within chart, charts within recording, equal recordings",
              "bootstrap": {"samples": bootstrap_samples, "seed": bootstrap_seed,
                            "unit": "song_family", "interval": "paired_percentile_95",
                            "seed_handling": "average matched seed metrics within recording before resampling"},
              "notes": ["Original/shuffled labels describe a synthetic intervention, not verified human quality ratings.",
                        "Score gaps use each model's own scale; compare preference rates rather than raw gap magnitudes across models.",
                        "Seed SD and family-bootstrap intervals measure different sources of variability.",
                        "Fractional first assigns 1/(1+number of tied competitors) if no competitor exceeds the original.",
                        "Random-first chance assumes exchangeable continuous scores among the original and its K candidates."],
              "splits": {}}
    for split in sorted({row["split"] for row in rows}):
        split_rows = [r for r in rows if r["split"] == split]
        seeds = sorted({r["seed"] for r in split_rows})
        output = {"seeds": seeds, "conditions": {}}
        result["splits"][split] = output
        for condition in sorted({r["condition"] for r in split_rows}, key=_condition_key):
            chosen = [r for r in split_rows if r["condition"] == condition]
            per_seed, matrices = {}, {}
            reference_ids = reference_families = names = None
            for seed in seeds:
                per_seed[str(seed)] = {}
                for method in METHODS:
                    selected = [r for r in chosen if r["seed"] == seed and r["method"] == method]
                    ids, families, current_names, matrix = _recording_metrics(selected, tie_tolerance)
                    if reference_ids is None:
                        reference_ids, reference_families, names = ids, families, current_names
                    _require((ids, families, current_names) == (reference_ids, reference_families, names),
                             "Metric coverage differs across methods/seeds")
                    matrices[seed, method] = matrix
                    per_seed[str(seed)][method] = {"metrics": dict(zip(names, map(float, matrix.mean(axis=0)))),
                                                  "comparisons": len(selected),
                                                  "charts": len({r['chart_id'] for r in selected}),
                                                  "recordings": len(ids), "families": len(set(families))}
            averages = {method: np.mean([matrices[seed, method] for seed in seeds], axis=0) for method in METHODS}
            across = {method: {metric: _statistics([per_seed[str(seed)][method]["metrics"][metric] for seed in seeds])
                               for metric in names} for method in METHODS}
            differences = {method: {metric: _statistics([
                per_seed[str(seed)][method]["metrics"][metric] - per_seed[str(seed)]["two_view"]["metrics"][metric]
                for seed in seeds]) for metric in names} for method in METHODS if method != "two_view"}
            record_summaries = {method: [{"recording_id": rid, "family_id": family,
                                         **dict(zip(names, map(float, vector)))}
                                        for rid, family, vector in zip(reference_ids, reference_families, average)]
                                for method, average in averages.items()}
            entry = {"per_seed": per_seed, "across_seeds": across,
                     "paired_seed_differences_vs_two_view": differences,
                     "seed_averaged_recording_metrics": record_summaries}
            output["conditions"][condition] = entry
            if bootstrap_samples:
                family_names = sorted(set(reference_families))
                _require(len(family_names) >= 2, "Family bootstrap requires at least two families")
                groups = [np.flatnonzero(np.asarray(reference_families) == family) for family in family_names]
                sizes = np.asarray([len(group) for group in groups])
                rng = np.random.default_rng(bootstrap_seed)
                draws = rng.integers(0, len(groups), size=(bootstrap_samples, len(groups)))
                denominator = sizes[draws].sum(axis=1, keepdims=True)
                boot = {}
                for method, average in averages.items():
                    sums = np.asarray([average[group].sum(axis=0) for group in groups])
                    boot[method] = sums[draws].sum(axis=1) / denominator
                entry["family_bootstrap"] = {
                    "families": len(groups),
                    "per_method": {method: {metric: _interval(average[:, col].mean(), boot[method][:, col])
                                            for col, metric in enumerate(names)} for method, average in averages.items()},
                    "paired_differences_vs_two_view": {
                        method: {metric: _interval((averages[method] - averages['two_view'])[:, col].mean(),
                                                   (boot[method] - boot['two_view'])[:, col])
                                 for col, metric in enumerate(names)} for method in METHODS if method != 'two_view'}}
    return result


def write_report(summary, output_path):
    """Write a compact reproducible Markdown summary (all rates in percent)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Frozen-model bar-shuffle benchmark", "", "No model fitting or score-threshold selection is performed by this report.", "",
             "Metrics average variants within charts, charts within recordings, and recordings equally. "
             "Values below are means across training seeds; ± denotes sample SD across seeds, in percentage points.", "",
             "Conditions are requested percentages of eligible bars selected for rearrangement. "
             "They are not percentages of all chart bars whose content changed: eligibility restrictions, "
             "group-size rounding and repeated patterns affect actual movement. "
             "The actual-changed fraction below uses all original chart bars as its denominator.", ""]
    for split, item in summary["splits"].items():
        lines += [f"## {split}", "", "| Target (% of eligible bars) | Mean actual changed bars (% of all bars) |",
                  "|---|---:|"]
        for condition, entry in item["conditions"].items():
            actual = entry["across_seeds"]["two_view"].get("actual_changed_fraction")
            if actual is not None:
                lines.append(f"| {condition} | {100*actual['mean']:.2f} |")
        lines += ["", "| Target (% of eligible bars) | Method | Pairwise preference (%) | Strict original-first (%) | Fractional original-first (%) |",
                  "|---|---|---:|---:|---:|"]
        for condition, entry in item["conditions"].items():
            for method, metrics in entry["across_seeds"].items():
                def rate(name):
                    v = metrics[name]
                    return f"{100*v['mean']:.2f}" + (f" ± {100*v['sample_sd']:.2f}" if v['sample_sd'] is not None else "")
                lines.append(f"| {condition} | {method} | {rate('pairwise_accuracy')} | {rate('original_first_strict')} | {rate('original_first_fractional')} |")
        lines += ["", "Paired family-bootstrap differences versus two-view (percentage points; fixed models/candidates):", "",
                  "| Target (% of eligible bars) | Method | Difference | 95% interval |", "|---|---|---:|---:|"]
        for condition, entry in item["conditions"].items():
            for method, metrics in entry.get("family_bootstrap", {}).get("paired_differences_vs_two_view", {}).items():
                v = metrics["pairwise_accuracy"]
                lines.append(f"| {condition} | {method} | {100*v['estimate']:+.2f} | [{100*v['lower_95']:+.2f}, {100*v['upper_95']:+.2f}] |")
        lines.append("")
    lines += ["## Interpretation", ""] + [f"- {note}" for note in summary["notes"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_summary(summary, output_stem):
    """Save PNG and PDF plots; error bars are family-bootstrap CIs, not seed SD."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    splits = list(summary["splits"])
    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 4.2), squeeze=False)
    colours = {"two_view": "#2878B5", "four_view": "#E08B27", "fusion": "#7C4DA5"}
    for ax, split in zip(axes[0], splits):
        entries = summary["splits"][split]["conditions"]
        conditions = list(entries)
        x = np.arange(len(conditions), dtype=float)
        for offset, method in zip((-.16, 0, .16), METHODS):
            y = np.asarray([entries[c]["across_seeds"][method]["pairwise_accuracy"]["mean"] for c in conditions]) * 100
            intervals = [entries[c].get("family_bootstrap", {}).get("per_method", {}).get(method, {}).get("pairwise_accuracy") for c in conditions]
            if all(intervals):
                low = np.asarray([v["lower_95"] for v in intervals]) * 100
                high = np.asarray([v["upper_95"] for v in intervals]) * 100
                # Percentile intervals need not contain the point estimate.
                ax.vlines(x + offset, low, high, color=colours[method], linewidth=1.5)
                ax.plot(x + offset, low, "_", color=colours[method])
                ax.plot(x + offset, high, "_", color=colours[method])
            ax.plot(x + offset, y, "o-", color=colours[method], label=method.replace("_", " "))
        ax.axhline(50, linestyle="--", color="0.55", linewidth=1)
        ax.set(xticks=x, xticklabels=conditions, xlabel="Requested fraction of eligible bars (%)", ylabel="Pairwise preference accuracy (%)", title=split.capitalize(), ylim=(0, 100))
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("Frozen model preference for original over shuffled charts")
    fig.text(.5, .01, "Means across training seeds; bars: paired song-family bootstrap 95% intervals\n"
             "Targets refer to eligible bars, not the fraction of all chart bars changed.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .94))
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [str(path) for path in paths]
