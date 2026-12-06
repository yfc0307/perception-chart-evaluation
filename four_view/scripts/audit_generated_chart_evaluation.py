"""Independent audit of generated-chart scoring; no inference/metric imports.

Uses the standard library to check immutable artifacts and recompute recording-
macro preferences, source scores, seed variation and bootstrap point estimates.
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
METHODS = ("two_view", "four_view", "fusion")
SEEDS = (20261202, 114514, 1919810)
PREFERENCES = ("ranked_vs_mug_preference", "ranked_vs_mapper_preference", "mapper_vs_mug_preference")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def preference(left, right, tolerance):
    delta = left - right
    return 0.5 if abs(delta) <= tolerance else float(delta > 0)


def record_metrics(scores, tolerance):
    """One recording; ranked references are averaged as individual comparisons."""
    ranked = scores["ranked"]
    require(bool(ranked) and len(scores["mug"]) == len(scores["mapper"]) == 1, "Invalid source multiplicity")
    mug, mapper = scores["mug"][0], scores["mapper"][0]
    ranked_mean = statistics.fmean(ranked)
    return {
        "ranked_mean_score": ranked_mean, "mug_mean_score": mug, "mapper_mean_score": mapper,
        "ranked_vs_mug_preference": statistics.fmean(preference(r, mug, tolerance) for r in ranked),
        "ranked_vs_mapper_preference": statistics.fmean(preference(r, mapper, tolerance) for r in ranked),
        "mapper_vs_mug_preference": preference(mapper, mug, tolerance),
        "ranked_minus_mug_score_gap": ranked_mean - mug,
        "ranked_minus_mapper_score_gap": ranked_mean - mapper,
        "mapper_minus_mug_score_gap": mapper - mug,
        "ranked_vs_mug_tie_rate": statistics.fmean(float(abs(r - mug) <= tolerance) for r in ranked),
        "ranked_vs_mapper_tie_rate": statistics.fmean(float(abs(r - mapper) <= tolerance) for r in ranked),
        "mapper_vs_mug_tie_rate": float(abs(mapper - mug) <= tolerance),
    }


def manual_fixture():
    # Comparing the ranked mean would tie (.4 vs .4), but two of three ranked
    # references beat MuG. The required result is 2/3 rather than 1/2.
    a = record_metrics({"ranked": [0., .6, .6], "mug": [.4], "mapper": [.6]}, 1e-6)
    require(a["ranked_vs_mug_preference"] == 2 / 3, "Manual multi-reference comparison fixture failed")
    require(a["ranked_vs_mapper_preference"] == 1 / 3, "Manual tied-reference fixture failed")
    b = record_metrics({"ranked": [.1], "mug": [.2], "mapper": [.2]}, 1e-6)
    require(statistics.fmean([a["ranked_vs_mug_preference"], b["ranked_vs_mug_preference"]]) == 1 / 3,
            "Manual equal-recording weighting fixture failed")
    require(b["mapper_vs_mug_preference"] == .5, "Manual generated tie fixture failed")


def audit(directory):
    directory = Path(directory).resolve()
    manifest, evaluation, summary, rows = [load(directory / name) for name in
        ("manifest.json", "evaluation.json", "summary.json", "scores.json")]
    require(evaluation["status"] == "passed" and not evaluation["training_performed"], "Scoring did not pass as frozen evaluation")
    for filename, key in (("manifest.json", "manifest_sha256"), ("scores.json", "scores_sha256"), ("summary.json", "summary_sha256")):
        require(sha(directory / filename) == evaluation[key], f"Changed scored artifact: {filename}")
    for path, expected in evaluation["implementation_sha256"].items():
        require(sha(path) == expected, f"Implementation changed: {path}")
    for path, expected in manifest["source_sha256"].items():
        require(sha(path) == expected, f"Source changed: {path}")
    for path, expected in evaluation["music_embedding_sha256"].items():
        require(sha(path) == expected, f"Music embedding changed: {path}")
    for checkpoint in evaluation["checkpoint_provenance"].values():
        require(sha(checkpoint["checkpoint"]) == checkpoint["sha256"], "Frozen checkpoint changed")
    require(evaluation["checkpoint_provenance"] == manifest["parent_checkpoint_provenance"], "Checkpoint cohort differs from parent")
    parent_dir = Path(manifest["parent_test_directory"])
    require(sha(parent_dir / "evaluation.json") == evaluation["parent_evaluation_sha256"], "Parent evaluation changed")
    entries = {e["chart_id"]: e for e in manifest["entries"]}
    require(len(entries) == len(manifest["entries"]) == 261, "Duplicate or missing manifest chart")
    counts = Counter(e["source"] for e in entries.values())
    require(counts == {"ranked": 107, "mug": 77, "mapper": 77}, "Wrong source cohort")
    targets = set(manifest["target_recording_ids"])
    require(len(targets) == 77, "Wrong recording cohort")
    recordings = {r["recording_id"]: r for r in map(json.loads,
        (ROOT.parent / "artifacts/processed/recordings.jsonl").read_text(encoding="utf-8").splitlines())}
    families = {}
    for entry in entries.values():
        rid = entry["recording_id"]
        require(rid in targets and recordings[rid]["split"] == "test", "Recording outside target test set")
        require(entry["family_id"] == recordings[rid]["split_group_id"], "Family identity mismatch")
        families[rid] = entry["family_id"]
        require(sha(entry["array_path"]) == entry["array_sha256"], "Encoded chart changed")
        for imported in entry.get("imports", {}).values():
            require(sha(imported["path"]) == imported["sha256"], "Imported file changed")
            require(sha(imported["source_path"]) == imported["sha256"], "Original imported source changed")
    require(len(set(families.values())) == 74, "Wrong family cohort")
    key = lambda r: (r["seed"], r["method"], r["chart_id"])
    expected = {(seed, method, cid) for seed in SEEDS for method in METHODS for cid in entries}
    keys = [key(r) for r in rows]
    require(len(rows) == len(expected) == 2349 and len(set(keys)) == len(keys) and set(keys) == expected,
            "Score cohort missing/duplicated")
    require(summary["counts"] == {"recordings":77,"families":74,"score_rows":2349,"charts":261,
                                   "charts_by_source":dict(counts)}, "Summary counts differ")
    require(evaluation["score_rows"] == len(rows), "Evaluation score count differs")
    tolerance = float(evaluation["protocol"]["tie_tolerance"])
    require(tolerance == summary["tie_tolerance"] == 1e-6, "Tie policy differs")
    groups = defaultdict(lambda: defaultdict(list))
    by_key = {}
    for row in rows:
        entry = entries[row["chart_id"]]
        require(all(row[k] == entry[k] for k in ("recording_id", "family_id", "source")), "Scored chart identity mismatch")
        require(math.isfinite(row["score"]), "Nonfinite score")
        require(all(row[k] == value for k, value in entry["descriptors"].items()), "Scored descriptor differs from manifest")
        groups[row["seed"], row["method"], row["recording_id"]][row["source"]].append(row["score"])
        by_key[key(row)] = row
    maximum_identity = 0.
    for cid in entries:
        cached = load(directory / "scored" / f"{cid}.json")
        require(cached["signature"] == evaluation["signature"], "Per-chart scoring signature mismatch")
        require(len(cached["rows"]) == 9, "Wrong per-chart score count")
        require({key(r) for r in cached["rows"]} == {(s,m,cid) for s in SEEDS for m in METHODS}, "Wrong per-chart score keys")
        for row in cached["rows"]:
            require(row == by_key[key(row)], "Per-chart and aggregate scores differ")
        require(bool(cached["identity_errors"]), "Missing identity control")
        for value in cached["identity_errors"]:
            require(math.isfinite(value) and 0 <= value <= 1e-5, "Identity control failed")
            maximum_identity = max(maximum_identity, value)
    require(maximum_identity == evaluation["identity_max_error"], "Identity maximum differs")
    parent_rows = load(parent_dir / "scores.json")
    original_scores = {}
    for row in parent_rows:
        previous = original_scores.setdefault(key(row), row["original_score"])
        require(previous == row["original_score"], "Parent original score differs across variants")
    original_error = max(abs(row["score"] - original_scores[key(row)]) for row in rows if row["source"] == "ranked")
    require(original_error <= 1e-5, "Ranked original scores differ from parent beyond tolerance")
    manual_fixture()
    max_difference = 0.
    def close(actual, declared, label):
        nonlocal max_difference
        difference = abs(actual - declared)
        max_difference = max(max_difference, difference)
        require(difference <= 1e-12, f"Independent metric mismatch: {label}")
    all_metrics, recomputed = {}, {}
    for seed in SEEDS:
        recomputed[str(seed)] = {}
        for method in METHODS:
            per_record = {rid: record_metrics(groups[seed, method, rid], tolerance) for rid in sorted(targets)}
            names = next(iter(per_record.values())).keys()
            point = {name: statistics.fmean(values[name] for values in per_record.values()) for name in names}
            all_metrics[seed, method] = point
            recomputed[str(seed)][method] = point
            for name, value in point.items():
                close(value, summary["per_seed"][str(seed)][method]["metrics"][name], f"{seed}/{method}/{name}")
            declared_records = {r["recording_id"]: r for r in summary["per_seed"][str(seed)][method]["per_recording"]}
            require(set(declared_records) == targets, "Per-recording summary cohort mismatch")
            for rid, values in per_record.items():
                for name, value in values.items():
                    close(value, declared_records[rid][name], f"{seed}/{method}/{rid}/{name}")
    across = {}
    for method in METHODS:
        across[method] = {}
        for name in all_metrics[SEEDS[0], method]:
            values = [all_metrics[seed, method][name] for seed in SEEDS]
            stats = {"mean": statistics.fmean(values), "sample_sd": statistics.stdev(values),
                     "minimum": min(values), "maximum": max(values)}
            across[method][name] = stats
            for stat, value in stats.items():
                close(value, summary["across_seeds"][method][name][stat], f"across/{method}/{name}/{stat}")
            close(stats["mean"], summary["family_bootstrap"][method][name]["estimate"], f"bootstrap point/{method}/{name}")
    result = {"status":"passed", "completed_utc":datetime.now(timezone.utc).isoformat(),
        "audit_script":str(Path(__file__).resolve()), "audit_script_sha256":sha(__file__),
        "counts":summary["counts"], "methods":list(METHODS), "seeds":list(SEEDS),
        "maximum_metric_absolute_discrepancy":max_difference,
        "ranked_original_max_difference_from_parent":original_error,
        "identity_max_absolute_score_error":maximum_identity,
        "checks": {"all_import_source_array_and_artifact_hashes":True, "checkpoint_identity":True,
                   "exact_shared_cohort":True, "recording_family_assignment":True,
                   "per_recording_preferences":True, "equal_recording_aggregation":True,
                   "seed_sample_sd":True, "bootstrap_point_estimates":True,
                   "ranked_original_score_reproduction":True, "manual_weighting_and_tie_fixtures":True},
        "recomputed_per_seed":recomputed, "recomputed_across_seeds":across,
        "published_preference_intervals": {m:{k:summary["family_bootstrap"][m][k] for k in PREFERENCES} for m in METHODS},
        "limitations":["Bootstrap interval endpoints were not independently recomputed by this audit.",
                       "Source is not a ground-truth quality label; generated chart preferences are model behavior.",
                       "Outputs include ranked-reference timing, difficulty-based candidate selection and logged postprocessing.",
                       "Generator training-set overlap is unknown; these recordings are held out from evaluator training."]}
    path = directory / "independent_audit.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result,indent=2),encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"status":"passed", "path":str(path), "counts":result["counts"],
        "maximum_metric_absolute_discrepancy":max_difference,
        "ranked_original_max_difference_from_parent":original_error,
        "identity_max_absolute_score_error":maximum_identity},indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/quality_extensions_v1/generated")
    audit(parser.parse_args().output)
