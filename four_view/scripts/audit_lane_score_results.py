"""Independent, read-only audit of frozen lane-diagnostic scores.

Only the audit JSON is written. This script imports neither the runner nor its
metrics/transform modules. The transformation audit is a separate artifact.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"two_view", "four_view", "fusion"}
MODES = {"global_mirror", "bar_mirror", "bar_permutation", "temporal_plus_bar_permutation"}
ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def same(actual, expected, label, tolerance=ATOL):
    require(math.isfinite(actual) and math.isfinite(expected), f"Nonfinite value: {label}")
    difference = abs(actual - expected)
    require(difference <= tolerance, f"Value mismatch: {label}: {actual} versus {expected}")
    return difference


def indexed(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        require(identity not in result, f"Duplicate identity: {identity}")
        result[identity] = row
    return result


def row_key(row):
    return (row["seed"], row["method"], row["chart_id"], row["condition"], row["variant_id"])


def aggregate(rows, tolerance):
    """Average comparisons within charts, then charts within recordings."""
    charts = defaultdict(list)
    for row in rows:
        charts[row["chart_id"]].append(row)
    recordings = defaultdict(list)
    for comparisons in charts.values():
        differences = [row["original_score"] - row["shuffled_score"] for row in comparisons]
        wins = sum(value > tolerance for value in differences)
        ties = sum(abs(value) <= tolerance for value in differences)
        losses = len(differences) - wins - ties
        recordings[comparisons[0]["recording_id"]].append({
            "pairwise_accuracy": (wins + ties / 2) / len(differences),
            "strict_win_rate": wins / len(differences), "tie_rate": ties / len(differences),
            "mean_score_gap": statistics.mean(differences),
            "mean_absolute_score_change": statistics.mean(abs(value) for value in differences),
            "original_first_strict": float(wins == len(differences)),
            "original_first_fractional": 1 / (1 + ties) if losses == 0 else 0.,
            "random_first_chance": 1 / (len(differences) + 1),
        })
    by_recording = {rid: {metric: statistics.mean(chart[metric] for chart in values)
                          for metric in values[0]} for rid, values in recordings.items()}
    return {metric: statistics.mean(values[metric] for values in by_recording.values())
            for metric in next(iter(by_recording.values()))}, by_recording


def describe_seeds(values):
    return {"n_seeds": len(values), "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "minimum": min(values), "maximum": max(values)}


def audit(output, split, parent):
    output, parent = Path(output).resolve(), Path(parent).resolve()
    directory, parent_directory = output / "lanes" / split, parent / split
    evaluation = load(directory / "evaluation.json")
    manifest = load(directory / "manifest.json")
    rows, summary = load(directory / "scores.json"), load(directory / "summary.json")
    parent_evaluation = load(parent_directory / "evaluation.json")
    parent_manifest = load(parent_directory / "candidates.json")
    parent_rows = load(parent_directory / "scores.json")
    protocol = evaluation["protocol"]
    require(evaluation["status"] == "passed" and evaluation["track"] == "lanes" and evaluation["split"] == split,
            "Lane evaluation has not passed for requested split")
    require(manifest["protocol"] == protocol and manifest["split"] == split, "Manifest protocol/split differs")
    require(not evaluation["training_performed"], "Evaluation says training occurred")
    seeds = protocol["model_seeds"]
    require(len(seeds) == len(set(seeds)) == 3 and set(protocol["methods"]) == METHODS, "Expected three seeds and methods")
    require(set(protocol["lane_modes"]) == MODES, "Unexpected lane conditions")
    tolerance = protocol["tie_tolerance"]
    require(summary["tie_tolerance"] == tolerance, "Summary tie tolerance differs")
    require(set(summary["splits"]) == {split}, "Summary split differs")
    for name in ("scores", "summary", "manifest"):
        require(sha256(directory / f"{name}.json") == evaluation[f"{name}_sha256"], f"Lane {name} hash changed")
    require(sha256(parent_directory / "evaluation.json") == evaluation["parent_evaluation_sha256"], "Parent evaluation hash changed")
    require(parent_evaluation["status"] == "passed" and parent_evaluation["split"] == split, "Parent evaluation failed")
    for name in ("candidates", "scores", "summary"):
        require(sha256(parent_directory / f"{name}.json") == parent_evaluation[f"{name}_sha256"], f"Parent {name} hash changed")
    require(manifest["parent_candidates_sha256"] == parent_evaluation["candidates_sha256"], "Lane manifest references another parent")
    require(evaluation["checkpoint_provenance"] == parent_evaluation["checkpoint_provenance"], "Checkpoint provenance changed from parent")
    require(manifest["implementation_sha256"] == evaluation["implementation_sha256"], "Preparation/scoring implementations differ")
    for path, expected in evaluation["implementation_sha256"].items():
        require(sha256(path) == expected, f"Implementation changed after evaluation: {path}")
    for item in evaluation["checkpoint_provenance"].values():
        require(sha256(item["checkpoint"]) == item["sha256"], "Frozen checkpoint hash changed")
    for path, expected in evaluation["music_embedding_sha256"].items():
        require(sha256(path) == expected, "Reused music embedding changed")
    scoring_protocol = load(directory / "scoring_protocol.json")
    require(scoring_protocol["signature"] == evaluation["signature"] and scoring_protocol["protocol"] == protocol,
            "Scoring protocol differs from completed evaluation")
    gate_path = output / "lanes/protocol_frozen.json"
    if split == "test":
        require(gate_path.is_file(), "Test evaluation needs the frozen validation gate")
    if gate_path.exists():
        gate = load(gate_path)
        require(gate["protocol"] == protocol and gate["implementation_sha256"] == evaluation["implementation_sha256"],
                "Frozen lane gate differs")
        require(sha256(output / "lanes/validation/evaluation.json") == gate["validation_sha256"], "Frozen validation evaluation changed")
    entries = indexed(manifest["entries"], lambda row: row["chart_id"])
    parent_entries = indexed(parent_manifest["charts"], lambda row: row["chart_id"])
    expected_chart_ids = {cid for cid, item in parent_entries.items() if item["variants"]}
    require(set(entries) == expected_chart_ids, "Lane cohort differs from all eligible parent charts")
    candidate_index, expected_rows = {}, set()
    mode_counts = Counter()
    for cid, item in entries.items():
        original = parent_entries[cid]
        require(all(item[key] == original[key] for key in ("recording_id", "family_id", "original", "original_sha256")),
                "Lane original identity differs from parent")
        require(sha256(item["original"]) == item["original_sha256"], "Original array hash changed")
        for variant in item["variants"]:
            identity = (cid, variant["condition"], variant["variant_id"])
            require(variant["condition"] in MODES and identity not in candidate_index, "Unknown/duplicate lane candidate")
            require(sha256(variant["path"]) == variant["sha256"], "Lane candidate array hash changed")
            candidate_index[identity] = variant
            mode_counts[variant["condition"]] += 1
            for seed in seeds:
                for method in METHODS:
                    expected_rows.add((seed, method, *identity))
    require(set(mode_counts) == MODES, "A lane condition has no candidates")
    expected_counts = {"charts": len(entries), "recordings": len({i["recording_id"] for i in entries.values()}),
                       "families": len({i["family_id"] for i in entries.values()}), "variants_by_condition": dict(mode_counts)}
    require(manifest["counts"] == expected_counts, "Lane manifest counts differ from entries")
    score_index = indexed(rows, row_key)
    require(set(score_index) == expected_rows and evaluation["score_rows"] == len(rows), "Incomplete candidate x seed x method score coverage")
    parent_originals = {}
    for row in parent_rows:
        key = (row["seed"], row["method"], row["chart_id"])
        previous = parent_originals.setdefault(key, row["original_score"])
        require(previous == row["original_score"], "Parent original scores are inconsistent")
    original_error, originals = 0., {}
    for row in rows:
        item = entries[row["chart_id"]]
        require(row["split"] == split and all(row[k] == item[k] for k in ("recording_id", "family_id")),
                "Score row recording/family/split differs")
        require(math.isfinite(row["original_score"]) and math.isfinite(row["shuffled_score"]), "Nonfinite score")
        key = (row["seed"], row["method"], row["chart_id"])
        require(originals.setdefault(key, row["original_score"]) == row["original_score"], "Original score varies across comparisons")
        original_error = max(original_error, same(row["original_score"], parent_originals[key], "archived original score",
                                                 protocol["identity_tolerance"]))
    cached_scores, identity_errors = {}, []
    for cid, item in entries.items():
        saved = load(directory / "scored" / f"{cid}.json")
        require(saved["signature"] == evaluation["signature"], "Per-chart cached signature differs")
        errors = saved["identity_errors"]
        require(len(errors) == 18 and all(math.isfinite(e) and 0 <= e <= protocol["identity_tolerance"] for e in errors),
                "Invalid/missing per-chart identity controls")
        identity_errors.extend(errors)
        for row in saved["rows"]:
            key = row_key(row)
            require(row["chart_id"] == cid and key not in cached_scores and score_index.get(key) == row,
                    "Per-chart cache differs from consolidated score table")
            cached_scores[key] = row
    require(set(cached_scores) == expected_rows, "Cached score coverage differs")
    same(max(identity_errors), evaluation["identity_max_error"], "maximum identity error")
    split_summary = summary["splits"][split]
    require(set(split_summary["conditions"]) == MODES and set(split_summary["seeds"]) == set(seeds), "Summary condition/seed coverage differs")
    independent, numerical, discrepancies = {}, {}, []
    for mode in sorted(MODES):
        condition = split_summary["conditions"][mode]
        per_seed = {}
        context = {}
        for seed in seeds:
            per_seed[str(seed)], context[str(seed)] = {}, {}
            for method in sorted(METHODS):
                selected = [r for r in rows if r["condition"] == mode and r["seed"] == seed and r["method"] == method]
                calculated, recordings = aggregate(selected, tolerance)
                per_seed[str(seed)][method] = calculated
                published = condition["per_seed"][str(seed)][method]
                require(published["comparisons"] == len(selected) and published["recordings"] == len(recordings), "Summary query counts differ")
                for metric, value in calculated.items():
                    if metric != "mean_absolute_score_change":
                        discrepancies.append(same(value, published["metrics"][metric], f"{mode}/{seed}/{method}/{metric}"))
                changes = [abs(r["original_score"] - r["shuffled_score"]) for r in selected]
                context[str(seed)][method] = {
                    "recording_macro_mean_absolute_score_change": calculated["mean_absolute_score_change"],
                    "pooled_pair_median_absolute_score_change": statistics.median(changes),
                    "pooled_pair_maximum_absolute_score_change": max(changes),
                    "pooled_pair_fraction_above_identity_tolerance": sum(v > protocol["identity_tolerance"] for v in changes) / len(changes),
                    "pooled_pair_fraction_tied_at_score_tolerance": sum(v <= tolerance for v in changes) / len(changes),
                }
        across = {}
        for method in sorted(METHODS):
            across[method] = {}
            for metric in per_seed[str(seeds[0])][method]:
                stats = describe_seeds([per_seed[str(seed)][method][metric] for seed in seeds])
                across[method][metric] = stats
                if metric == "mean_absolute_score_change":
                    continue
                published = condition["across_seeds"][method][metric]
                require(published["n_seeds"] == stats["n_seeds"], "Summary seed count differs")
                for field in ("mean", "sample_sd", "minimum", "maximum"):
                    discrepancies.append(same(stats[field], published[field], f"{mode}/{method}/{metric}/{field}"))
        independent[mode] = {"per_seed": per_seed, "across_seeds": across}
        numerical[mode] = context
    # Exploratory descriptive comparison. Verify correspondence using the
    # explicit temporal_parent IDs, not a coincidental match in row ordering.
    combined_mode = "temporal_plus_bar_permutation"
    combined_mapping = {}
    for (cid, mode, vid), variant in candidate_index.items():
        if mode == combined_mode:
            temporal = (cid, variant["temporal_parent"])
            require(temporal not in combined_mapping, "A temporal parent has multiple combined descendants")
            combined_mapping[temporal] = vid
    temporal_candidates = {(cid, v["variant_id"]) for cid, item in parent_entries.items() for v in item["variants"] if v["condition"] == "100"}
    matched = set(combined_mapping) == temporal_candidates
    exploratory = {"post_hoc_descriptive_comparison": True,
                   "interpretation": "Preference change after adding lane permutation; not a preplanned hypothesis or new significance test.",
                   "exact_matched_variant_cohorts": matched, "combined_parent_variants": len(combined_mapping),
                   "parent_temporal_100_variants": len(temporal_candidates),
                   "missing_temporal_parents": len(temporal_candidates - set(combined_mapping)),
                   "unexpected_temporal_parents": len(set(combined_mapping) - temporal_candidates)}
    if matched:
        differences = {}
        for method in sorted(METHODS):
            per_seed = {}
            for seed in seeds:
                selected = [r for r in parent_rows if r["condition"] == "100" and r["seed"] == seed and r["method"] == method]
                temporal_values, _ = aggregate(selected, tolerance)
                combined_values = independent[combined_mode]["per_seed"][str(seed)][method]
                per_seed[str(seed)] = {
                    "temporal_original_preference": temporal_values["pairwise_accuracy"],
                    "combined_original_preference": combined_values["pairwise_accuracy"],
                    "combined_minus_temporal_preference": combined_values["pairwise_accuracy"] - temporal_values["pairwise_accuracy"],
                    "combined_minus_temporal_mean_signed_gap": combined_values["mean_score_gap"] - temporal_values["mean_score_gap"],
                }
            differences[method] = {"per_seed": per_seed,
                "preference_difference_across_seeds": describe_seeds([v["combined_minus_temporal_preference"] for v in per_seed.values()]),
                "signed_gap_difference_across_seeds": describe_seeds([v["combined_minus_temporal_mean_signed_gap"] for v in per_seed.values()])}
        exploratory["methods"] = differences
    return {
        "status": "passed", "split": split, "audit_script": str(Path(__file__).resolve()), "audit_script_sha256": sha256(__file__),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_sha256": sha256(directory / "evaluation.json"), "manifest_sha256": sha256(directory / "manifest.json"),
        "scores_sha256": sha256(directory / "scores.json"), "summary_sha256": sha256(directory / "summary.json"),
        "counts": {**expected_counts, "score_rows": len(rows), "seeds": seeds, "methods": sorted(METHODS)},
        "checks": {"artifact_code_checkpoint_music_and_candidate_hashes_match": True,
                   "exact_candidate_seed_method_coverage": True, "all_eligible_parent_charts_included": True,
                   "cached_and_consolidated_scores_identical": True, "archived_original_scores_reproduced": True,
                   "independent_hierarchical_preferences_and_gaps_match": True, "independent_seed_statistics_match": True},
        "lane_validation_freeze_gate_present": gate_path.exists(),
        "maximum_metric_absolute_discrepancy": max(discrepancies, default=0.),
        "maximum_archived_original_score_difference": original_error,
        "identity_maximum_error": max(identity_errors), "tie_tolerance": tolerance,
        "independently_recomputed": independent, "score_change_diagnostics": numerical,
        "combined_vs_temporal_exploratory": exploratory,
        "limitations": ["Transformation validity is audited separately; this script verifies candidate hashes and score computation artifacts.",
                        "Absolute score change measures sensitivity, not whether the original chart is preferred or higher quality.",
                        "Absolute score scales should not be directly compared across model types.",
                        "No additional hypothesis tests or confidence intervals are fitted by this audit.",
                        "Bootstrap interval endpoints are not independently recomputed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/quality_extensions_v1")
    parser.add_argument("--parent", type=Path, default=ROOT / "artifacts/bar_shuffle_v1")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    result = audit(args.output, args.split, args.parent)
    path = args.output.resolve() / "lanes" / args.split / "independent_audit.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"status": result["status"], "path": str(path), "counts": result["counts"],
                      "maximum_metric_absolute_discrepancy": result["maximum_metric_absolute_discrepancy"],
                      "maximum_archived_original_score_difference": result["maximum_archived_original_score_difference"],
                      "combined_exactly_matches_parent_temporal_cohort": result["combined_vs_temporal_exploratory"]["exact_matched_variant_cohorts"]}, indent=2))


if __name__ == "__main__":
    main()
