"""Independently audit completed bar-shuffle results without running any model.

Uses only the Python standard library and does not import the benchmark runner,
shuffle implementation, or metrics module. Inputs are read-only; the sole output
is independent_result_audit.json in the evaluated results directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_METHODS = {"two_view", "four_view", "fusion"}
EXPECTED_CONDITIONS = {"25", "50", "100"}
ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_name(value):
    return "validation" if value == "val" else value


def close(actual, expected, label):
    require(math.isfinite(actual) and math.isfinite(expected), f"Nonfinite metric: {label}")
    require(abs(actual - expected) <= ATOL, f"Independent metric mismatch: {label}: {actual} versus {expected}")
    return abs(actual - expected)


def unique_index(rows, key, label):
    result = {}
    for row in rows:
        value = row[key]
        require(value not in result, f"Duplicate {label}: {value}")
        result[value] = row
    return result


def source_manifests(manifest, split):
    paths = {}
    for filename in manifest["inputs_sha256"]:
        name = Path(filename).name
        if name in {"charts.jsonl", "recordings.jsonl", "split_manifest.json"}:
            require(name not in paths, f"Ambiguous source manifest {name}")
            paths[name] = Path(filename)
    require(len(paths) == 3, "Three source manifests are required")
    records = unique_index(read_jsonl(paths["recordings.jsonl"]), "recording_id", "source recording")
    charts = unique_index(read_jsonl(paths["charts.jsonl"]), "chart_id", "source chart")
    groups = unique_index(read_json(paths["split_manifest.json"])["groups"], "split_group_id", "source family")
    grouped_recordings = {}
    for family, group in groups.items():
        group_split = split_name(group["split"])
        require(group_split in {"train", "validation", "test"}, "Unknown source split")
        for rid in group["recording_ids"]:
            require(rid not in grouped_recordings, "A recording belongs to multiple families/splits")
            grouped_recordings[rid] = (family, group_split)
    require(set(grouped_recordings) == set(records), "Family manifest and recording manifest disagree")
    for rid, record in records.items():
        require(grouped_recordings[rid] == (record["split_group_id"], split_name(record["split"])),
                "Recording split/family assignment differs from split manifest")
    for chart in charts.values():
        require(chart["recording_id"] in records, "Source chart references an unknown recording")
        require(grouped_recordings[chart["recording_id"]] == (chart["split_group_id"], split_name(chart["split"])),
                "Chart split/family differs from recording and split manifests")
    expected_charts = {cid for cid, row in charts.items() if split_name(row["split"]) == split}
    actual_charts = {row["chart_id"] for row in manifest["charts"]}
    require(actual_charts == expected_charts, "Candidate manifest omits/adds charts relative to the source split")
    families_by_split = {part: sorted(family for family, group in groups.items() if split_name(group["split"]) == part)
                         for part in ("train", "validation", "test")}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not set(families_by_split[a]) & set(families_by_split[b]), "Source song families cross splits")
    return charts, records, families_by_split


def score_key(row):
    return (row["seed"], row["method"], row["chart_id"], row["condition"], row["variant_id"])


def independent_metrics(rows, tolerance):
    """Python lists/statistics implementation, independent of NumPy summaries."""
    chart_rows = defaultdict(list)
    for row in rows:
        chart_rows[row["chart_id"]].append(row)
    recording_values = defaultdict(list)
    for comparisons in chart_rows.values():
        differences = [r["original_score"] - r["shuffled_score"] for r in comparisons]
        wins = sum(value > tolerance for value in differences)
        ties = sum(abs(value) <= tolerance for value in differences)
        losses = len(differences) - wins - ties
        values = {
            "pairwise_accuracy": (wins + ties / 2) / len(differences),
            "strict_win_rate": wins / len(differences),
            "tie_rate": ties / len(differences),
            "mean_score_gap": statistics.mean(differences),
            "original_first_strict": float(wins == len(differences)),
            "original_first_fractional": 1 / (1 + ties) if not losses else 0.,
            "random_first_chance": 1 / (1 + len(differences)),
            "actual_changed_fraction": statistics.mean(r["actual_changed_fraction"] for r in comparisons),
        }
        recording_values[comparisons[0]["recording_id"]].append(values)
    by_recording = {
        rid: {name: statistics.mean(chart[name] for chart in values) for name in values[0]}
        for rid, values in recording_values.items()}
    overall = {name: statistics.mean(values[name] for values in by_recording.values())
               for name in next(iter(by_recording.values()))}
    return overall, by_recording


def audit(output, split, results_dir=None):
    directory = Path(output).resolve() / split
    results = Path(results_dir).resolve() if results_dir else directory
    manifest_path = directory / "candidates.json"
    manifest = read_json(manifest_path)
    evaluation = read_json(results / "evaluation.json")
    summary = read_json(results / "summary.json")
    rows = read_json(results / "scores.json")
    protocol = manifest["protocol"]
    require(evaluation["status"] == "passed" and evaluation["split"] == split, "Evaluation has not passed for requested split")
    require(manifest["split"] == split and evaluation["protocol"] == protocol, "Protocol or split mismatch")
    require(not evaluation["training_performed"], "Evaluation report says training was performed")
    require(len(protocol["methods"]) == 3 and set(protocol["methods"]) == EXPECTED_METHODS,
            "Expected exactly three scoring methods")
    conditions = {str(round(100 * value)) for value in protocol["fractions"]}
    require(conditions == EXPECTED_CONDITIONS, "Expected all three prescribed shuffle conditions")
    seeds = protocol["model_seeds"]
    require(len(seeds) == len(set(seeds)) == 3, "Expected three distinct training seeds")
    for name, path in (("scores", results / "scores.json"), ("summary", results / "summary.json"), ("candidates", manifest_path)):
        require(sha256(path) == evaluation[f"{name}_sha256"], f"Recorded {name} artifact hash differs")
    for filename, expected in manifest["inputs_sha256"].items():
        require(sha256(filename) == expected, f"Source input hash changed: {filename}")
    source_charts, source_records, source_families = source_manifests(manifest, split)
    require(set(summary["splits"]) == {split}, "Summary contains an unexpected split")
    split_summary = summary["splits"][split]
    require(set(split_summary["seeds"]) == set(seeds), "Summary seed coverage differs")
    require(set(split_summary["conditions"]) == EXPECTED_CONDITIONS, "Summary is missing a shuffle condition")
    tolerance = protocol["tie_tolerance"]
    require(summary["tie_tolerance"] == tolerance, "Tie threshold differs from frozen protocol")
    charts = unique_index(manifest["charts"], "chart_id", "candidate chart")
    expected_rows, candidate_lookup, actual_keys = set(), {}, set()
    variant_counts = defaultdict(int)
    for cid, item in charts.items():
        source = source_charts[cid]
        require(item["recording_id"] == source["recording_id"] and item["family_id"] == source["split_group_id"],
                "Candidate chart identity differs from source")
        require(sha256(item["original"]) == item["original_sha256"], "Original candidate hash changed")
        require(item["original_render_matches_source"], "Original render identity did not pass")
        for variant in item["variants"]:
            require(variant["condition"] in EXPECTED_CONDITIONS, "Unknown candidate condition")
            require(sha256(variant["path"]) == variant["sha256"], "Shuffled candidate hash changed")
            require(variant["audit"]["status"] == "ok" and all(variant["audit"]["checks"].values()),
                    "Generated candidate failed validity checks")
            key = (cid, variant["condition"], variant["variant_id"])
            require(key not in candidate_lookup, "Duplicate candidate identity")
            candidate_lookup[key] = variant
            variant_counts[variant["condition"]] += 1
            for seed in seeds:
                for method in EXPECTED_METHODS:
                    expected_rows.add((seed, method, *key))
    require(set(variant_counts) == EXPECTED_CONDITIONS, "Candidate manifest lacks a condition")
    expected_counts = {
        "source_charts": len(charts),
        "source_recordings": sum(split_name(row["split"]) == split for row in source_records.values()),
        "source_families": len(source_families[split]),
        "eligible_charts": len({key[0] for key in candidate_lookup}),
        "variants": len(candidate_lookup), "by_condition": dict(variant_counts),
    }
    require(manifest["counts"] == expected_counts, "Candidate manifest count fields differ from actual candidates")
    require(evaluation["counts"] == expected_counts, "Evaluation count fields differ from actual candidates")
    indexed_scores, original_values = {}, {}
    for row in rows:
        key = score_key(row)
        require(key not in actual_keys, "Duplicate score row")
        actual_keys.add(key)
        require(key in expected_rows and row["split"] == split, "Unexpected scored candidate or split")
        item = charts[row["chart_id"]]
        require(all(row[name] == item[name] for name in ("chart_id", "recording_id", "family_id")),
                "Score row identity differs from candidate manifest")
        require(math.isfinite(row["original_score"]) and math.isfinite(row["shuffled_score"]), "Nonfinite score")
        original_key = (row["seed"], row["method"], row["chart_id"])
        previous = original_values.setdefault(original_key, row["original_score"])
        require(previous == row["original_score"], "Original score was not reused consistently")
        variant = candidate_lookup[(row["chart_id"], row["condition"], row["variant_id"])]
        close(row["actual_changed_fraction"], variant["audit"]["actual_changed_fraction"], "changed fraction")
        indexed_scores[key] = row
    require(actual_keys == expected_rows, "Scores do not cover every candidate, seed and method")
    require(evaluation["score_rows"] == len(rows), "Evaluation row count differs")
    identity_max = 0.
    expected_controls = {f"{method}_{seed}" for method in EXPECTED_METHODS for seed in seeds}
    cache_rows = {}
    for cid in charts:
        cache = read_json(results / "chart_scores" / f"{cid}.json")
        require(cache["signature"] == evaluation["signature"] and cache["chart_id"] == cid, "Per-chart cache provenance differs")
        controls = cache["identity_absolute_score_errors"]
        require(set(controls) == expected_controls, "Missing identity control")
        require(all(math.isfinite(value) and 0 <= value <= protocol["identity_score_tolerance"] for value in controls.values()),
                "Identity control exceeds protocol tolerance")
        identity_max = max(identity_max, *controls.values())
        for row in cache["rows"]:
            key = score_key(row)
            require(key not in cache_rows and row["chart_id"] == cid, "Duplicate or misfiled cached score")
            require(key in indexed_scores and row == indexed_scores[key], "Per-chart score differs from combined scores")
            cache_rows[key] = row
    require(set(cache_rows) == expected_rows, "Per-chart caches do not cover complete score table")
    close(identity_max, evaluation["identity_max_absolute_score_error"], "identity control maximum")
    independently_computed, diagnostics, differences = {}, {}, []
    for condition in sorted(EXPECTED_CONDITIONS, key=int):
        condition_summary = split_summary["conditions"][condition]
        independent_seed_metrics = {}
        diagnostic_methods = {}
        for seed in seeds:
            require(set(condition_summary["per_seed"][str(seed)]) == EXPECTED_METHODS,
                    "Summary per-seed method coverage differs")
            independent_seed_metrics[str(seed)] = {}
            diagnostic_methods[str(seed)] = {}
            for method in sorted(EXPECTED_METHODS):
                selected = [r for r in rows if r["condition"] == condition and r["seed"] == seed and r["method"] == method]
                calculated, by_recording = independent_metrics(selected, tolerance)
                independent_seed_metrics[str(seed)][method] = calculated
                published = condition_summary["per_seed"][str(seed)][method]
                require(published["comparisons"] == len(selected), "Per-seed comparison count differs")
                require(published["charts"] == len({r['chart_id'] for r in selected}), "Per-seed chart count differs")
                require(published["recordings"] == len(by_recording), "Per-seed recording count differs")
                require(published["families"] == len({r['family_id'] for r in selected}), "Per-seed family count differs")
                for metric, value in calculated.items():
                    differences.append(close(value, published["metrics"][metric], f"{condition}/{seed}/{method}/{metric}"))
                abs_gaps = [abs(r["original_score"] - r["shuffled_score"]) for r in selected]
                diagnostic_methods[str(seed)][method] = {
                    "comparisons": len(selected),
                    "pooled_pair_tie_fraction": sum(gap <= tolerance for gap in abs_gaps) / len(abs_gaps),
                    "recording_macro_tie_fraction": calculated["tie_rate"],
                    "median_absolute_score_gap": statistics.median(abs_gaps),
                    "minimum_absolute_score_gap": min(abs_gaps),
                    "maximum_absolute_score_gap": max(abs_gaps),
                    "pooled_fraction_gap_at_most_max_identity_error": sum(gap <= identity_max for gap in abs_gaps) / len(abs_gaps),
                }
        across = {}
        for method in sorted(EXPECTED_METHODS):
            across[method] = {}
            for metric in independent_seed_metrics[str(seeds[0])][method]:
                values = [independent_seed_metrics[str(seed)][method][metric] for seed in seeds]
                calculated = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
                              "minimum": min(values), "maximum": max(values), "n_seeds": len(values)}
                across[method][metric] = calculated
                published = condition_summary["across_seeds"][method][metric]
                require(published["n_seeds"] == len(values), "Across-seed sample count differs")
                for name in ("mean", "sample_sd", "minimum", "maximum"):
                    differences.append(close(calculated[name], published[name], f"{condition}/{method}/{metric}/{name}"))
                if "family_bootstrap" in condition_summary:
                    estimate = condition_summary["family_bootstrap"]["per_method"][method][metric]["estimate"]
                    differences.append(close(calculated["mean"], estimate, "bootstrap point estimate"))
            if method != "two_view":
                for metric in independent_seed_metrics[str(seeds[0])][method]:
                    delta = [independent_seed_metrics[str(seed)][method][metric] - independent_seed_metrics[str(seed)]["two_view"][metric] for seed in seeds]
                    published = condition_summary["paired_seed_differences_vs_two_view"][method][metric]
                    for name, value in (("mean", statistics.mean(delta)), ("sample_sd", statistics.stdev(delta)),
                                        ("minimum", min(delta)), ("maximum", max(delta))):
                        differences.append(close(value, published[name], f"paired difference/{condition}/{method}/{metric}/{name}"))
        independently_computed[condition] = {"per_seed": independent_seed_metrics, "across_seeds": across}
        diagnostics[condition] = diagnostic_methods
    return {
        "status": "passed", "audit_script": str(Path(__file__).resolve()), "audit_script_sha256": sha256(__file__),
        "completed_utc": datetime.now(timezone.utc).isoformat(), "split": split,
        "candidate_manifest": str(manifest_path), "results_directory": str(results),
        "archived_results_audit": results != directory,
        "inputs": {"scores_sha256": sha256(results / 'scores.json'), "summary_sha256": sha256(results / 'summary.json'),
                   "evaluation_sha256": sha256(results / 'evaluation.json'), "candidates_sha256": sha256(manifest_path)},
        "counts": {"source_charts": len(charts), "source_recordings": sum(split_name(r['split']) == split for r in source_records.values()),
                   "source_families": len(source_families[split]), "eligible_charts": len({key[0] for key in candidate_lookup}),
                   "variants": len(candidate_lookup), "variants_by_condition": dict(variant_counts),
                   "score_rows": len(rows), "seeds": seeds, "methods": sorted(EXPECTED_METHODS)},
        "checks": {"all_source_and_candidate_hashes_match": True, "source_split_family_assignments_disjoint": True,
                   "complete_source_split_preserved": True, "all_methods_seeds_candidate_cohorts_match": True,
                   "all_three_conditions_present": True, "per_chart_and_combined_scores_identical": True,
                   "independent_hierarchical_metrics_match": True, "independent_seed_statistics_match": True},
        "comparison_absolute_tolerance": ATOL, "maximum_metric_absolute_discrepancy": max(differences, default=0.),
        "identity_max_absolute_score_error": identity_max, "tie_tolerance": tolerance,
        "independently_recomputed_metrics": independently_computed, "numerical_context": diagnostics,
        "limitations": ["No model inference, training, or candidate regeneration is performed by this audit.",
                        "Bootstrap point estimates are checked, but bootstrap interval endpoints are not independently recomputed.",
                        "Median absolute score gaps are pooled descriptive diagnostics; primary metrics retain recording-macro weighting.",
                        "Family disjointness is verified against the existing approximate grouping, not a new acoustic duplicate search."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/bar_shuffle_v1")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--results-dir", type=Path, help="Optional archived results directory; audit is written there")
    args = parser.parse_args()
    result = audit(args.output, args.split, args.results_dir)
    results = args.results_dir.resolve() if args.results_dir else args.output.resolve() / args.split
    path = results / "independent_result_audit.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"status": result["status"], "path": str(path), "counts": result["counts"],
                      "maximum_metric_absolute_discrepancy": result["maximum_metric_absolute_discrepancy"],
                      "identity_max_absolute_score_error": result["identity_max_absolute_score_error"]}, indent=2))


if __name__ == "__main__":
    main()
