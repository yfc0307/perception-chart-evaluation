"""Compare fixed retrieval galleries with paired query-family bootstrap intervals."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from .evaluate import _query_statistics, _validated_inputs, retrieval_metrics


@dataclass
class ScoreArchive:
    scores: np.ndarray
    audio_ids: list[str]
    chart_ids: list[str]
    chart_recording_ids: list[str]
    family_ids: list[str]
    path: str
    sha256: str


def _string_vector(value, name):
    value = np.asarray(value)
    if value.ndim != 1 or value.dtype.kind != "U":
        raise ValueError(f"{name} must be a one-dimensional Unicode string array")
    result = value.tolist()
    if any(not item.strip() for item in result):
        raise ValueError(f"{name} contains an empty identifier")
    return result


def load_score_archive(path) -> ScoreArchive:
    """Load scores without pickle and canonicalize axes for deterministic ties."""
    path = Path(path)
    required = ("scores", "audio_ids", "chart_ids", "chart_recording_ids", "family_ids")
    with np.load(path, allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"Score archive is missing: {sorted(missing)}")
        scores = np.asarray(archive["scores"])
        if scores.dtype.kind not in "biuf":
            raise ValueError("scores must contain real numeric values")
        ids = {name: _string_vector(archive[name], name) for name in required[1:]}
    scores, aids, cids = _validated_inputs(
        scores, ids["audio_ids"], ids["chart_recording_ids"], ids["chart_ids"],
    )
    if len(ids["family_ids"]) != len(aids):
        raise ValueError("family_ids must have one entry per recording")
    rows = np.argsort(aids, kind="stable")
    columns = np.argsort(ids["chart_ids"], kind="stable")
    return ScoreArchive(
        scores=scores[np.ix_(rows, columns)],
        audio_ids=[aids[index] for index in rows],
        chart_ids=[ids["chart_ids"][index] for index in columns],
        chart_recording_ids=[cids[index] for index in columns],
        family_ids=[ids["family_ids"][index] for index in rows],
        path=str(path.resolve()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _check_same_gallery(reference: ScoreArchive, candidate: ScoreArchive):
    for key in ("audio_ids", "chart_ids", "chart_recording_ids", "family_ids"):
        if getattr(reference, key) != getattr(candidate, key):
            raise ValueError(f"Comparison requires identical {key} mappings across methods")


def _bootstrap_recording_weights(family_ids, samples, seed):
    """Each draw selects families, retaining all their recordings with multiplicity."""
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    families = sorted(set(family_ids))
    family_index = {value: index for index, value in enumerate(families)}
    owner = np.asarray([family_index[value] for value in family_ids])
    rng = np.random.default_rng(seed)
    weights = np.empty((samples, len(family_ids)), dtype=np.float64)
    for index in range(samples):
        selected = rng.integers(0, len(families), len(families))
        multiplicity = np.bincount(selected, minlength=len(families))[owner]
        weights[index] = multiplicity / multiplicity.sum()
    return weights


def _recording_scores(archive: ScoreArchive):
    ap, _, _, macro_rr = _query_statistics(
        archive.scores, archive.audio_ids, archive.chart_recording_ids,
    )
    return np.column_stack((ap, macro_rr, (ap + macro_rr) / 2))


def compare_archives(reference_name: str, reference_path, methods: Mapping[str, str | Path],
                     *, bootstrap_samples: int = 2000, seed: int = 20261202):
    """Differences are candidate minus reference, with shared resampling draws."""
    if not reference_name.strip() or any(not name.strip() for name in methods):
        raise ValueError("Method names must be nonempty")
    if reference_name in methods:
        raise ValueError("Reference name must not be repeated among methods")
    if not methods:
        raise ValueError("At least one comparison method is required")
    reference = load_score_archive(reference_path)
    archives = {reference_name: reference}
    for name, path in methods.items():
        archives[name] = load_score_archive(path)
        _check_same_gallery(reference, archives[name])
    weights = _bootstrap_recording_weights(reference.family_ids, bootstrap_samples, seed)
    reference_values = _recording_scores(reference)
    result = {
        "reference": reference_name,
        "difference_direction": "method_minus_reference; positive favors the named method",
        "counts": {"recordings": len(reference.audio_ids), "charts": len(reference.chart_ids),
                   "families": len(set(reference.family_ids))},
        "tie_policy": "stable_sorted_id_gallery_order",
        "bootstrap": {
            "samples": bootstrap_samples, "seed": seed,
            "resampling": "paired_query_family_clusters_with_fixed_candidate_galleries",
            "shared_draws_across_methods": True,
            "confidence_level": 0.95,
            "interval_method": "percentile",
            "multiplicity_adjustment": "none; intervals are marginal",
            "scope": "query-family uncertainty conditional on fixed trained models and galleries; excludes training-seed variation",
        },
        "methods": {},
    }
    metric_names = ("audio_mAP", "chart_macro_MRR", "mean_score")
    for name, archive in archives.items():
        differences = _recording_scores(archive) - reference_values
        point = differences.mean(axis=0)
        draws = weights @ differences
        intervals = {
            key: {"estimate": float(point[index]),
                  "lower_95": float(np.quantile(draws[:, index], 0.025)),
                  "upper_95": float(np.quantile(draws[:, index], 0.975))}
            for index, key in enumerate(metric_names)
        }
        result["methods"][name] = {
            "source_archive": archive.path,
            "source_sha256": archive.sha256,
            "metrics": retrieval_metrics(archive.scores, archive.audio_ids,
                                         archive.chart_recording_ids, archive.chart_ids),
            "difference_vs_reference": intervals,
        }
    return result


def render_report(result):
    """Generate a concise report without turning a confidence interval into a claim."""
    reference = result["reference"]
    counts = result["counts"]
    lines = [
        "# Fixed-gallery retrieval comparison", "",
        f"Reference: **{reference}**. Identical galleries contain {counts['recordings']} recordings, "
        f"{counts['charts']} charts, and {counts['families']} song families.", "",
        "| Method | Audio mAP | Audio Hit@1 | Audio Hit@5 | Chart macro MRR | Chart macro Recall@1 | Mean score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, item in result["methods"].items():
        metrics = item["metrics"]
        audio, chart = metrics["audio_to_chart"], metrics["chart_to_audio"]
        lines.append(f"| {name} | {audio['mAP']:.4f} | {audio['hit_rate@1']:.2%} | "
                     f"{audio['hit_rate@5']:.2%} | {chart['macro_MRR']:.4f} | "
                     f"{chart['macro_recall@1']:.2%} | {metrics['selection_score']:.4f} |")
    lines.extend([
        "", "## Paired differences", "",
        f"Each value is **method minus {reference}**, followed by its 95% interval. "
        "Positive values favor the named method; negative values favor the reference.", "",
        "| Method | Difference in audio mAP | Difference in chart macro MRR | Difference in mean score |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name, item in result["methods"].items():
        if name == reference:
            continue
        cells = []
        for key in ("audio_mAP", "chart_macro_MRR", "mean_score"):
            value = item["difference_vs_reference"][key]
            cells.append(f"{value['estimate']:+.4f} [{value['lower_95']:+.4f}, {value['upper_95']:+.4f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    bootstrap = result["bootstrap"]
    lines.extend([
        "", f"Intervals use {bootstrap['samples']:,} paired query-family bootstrap resamples "
        f"with seed {bootstrap['seed']}. All methods share the same resampling draws. "
        "Candidate galleries remain fixed. Recordings have equal weight; chart reciprocal ranks "
        "are averaged within each recording before recording-level comparison.", "",
        "These are marginal intervals without a multiple-comparison correction. They describe "
        "query-family uncertainty for the fitted models, not variability across training seeds. "
        "The mean score averages audio mAP and chart macro MRR; it is not an accuracy percentage.", "",
        "## Source archives", "",
    ])
    for name, item in result["methods"].items():
        lines.append(f"- {name}: `{item['source_archive']}`; SHA-256 `{item['source_sha256']}`.")
    return "\n".join(lines) + "\n"


def _named_path(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected NAME=PATH")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Expected nonempty NAME=PATH")
    return name, path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=_named_path, required=True)
    parser.add_argument("--method", type=_named_path, action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", help="Optional Markdown report path")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(argv)
    if len({name for name, _ in args.method}) != len(args.method):
        parser.error("Method names must be unique")
    result = compare_archives(*args.reference, dict(args.method),
                              bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_report(result), encoding="utf-8")
    print(json.dumps({"reference": result["reference"], "counts": result["counts"],
                      "methods": {name: item["metrics"]["selection_score"]
                                  for name, item in result["methods"].items()}}, indent=2))


if __name__ == "__main__":
    main()
