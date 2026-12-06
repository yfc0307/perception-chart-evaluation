"""Paired, fixed-gallery validation comparison of the matched A-C and four-view runs.

Reads only verified best-checkpoint validation artifacts. No model execution,
training, test evaluation, checkpoint selection, fusion fitting or data changes
occur here. Each model's best checkpoint was selected using A-C validation.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "src")]

import numpy as np

from music_chart.audio import atomic_json, sha256_file
from music_chart.evaluate import _validated_inputs, _query_statistics, retrieval_metrics
from fourview.config import load_config


BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 20261202
ID_KEYS = ("audio_ids", "chart_ids", "chart_recording_ids", "family_ids")
BOOTSTRAP_METRICS = ("audio_mAP", "chart_macro_MRR", "selection_score")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configuration_differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(set(left) | set(right)):
            name = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                result.append(name)
            else:
                result.extend(configuration_differences(left[key], right[key], name))
        return result
    return [] if left == right else [path]


def verify_matched_configs(baseline, candidate):
    require(set(baseline["model"]["views"]) == {"A", "C"}, "Baseline must contain exactly A,C")
    require(set(candidate["model"]["views"]) == {"A", "S", "C", "V"}, "Candidate must contain exactly A,S,C,V")
    differences = configuration_differences(baseline, candidate)
    require(set(differences) == {"model.views", "run_dir"},
            f"Matched configurations must differ only in model.views and run_dir: {differences}")
    require(baseline["evaluation"]["selection_pair"] == candidate["evaluation"]["selection_pair"] == "A-C",
            "Both checkpoints must be selected by A-C validation")
    return differences


def verify_identical_galleries(baseline, candidate):
    for key in ID_KEYS:
        require(key in baseline and key in candidate, f"Missing gallery identity field: {key}")
        require(np.array_equal(baseline[key], candidate[key]), f"Gallery identity/order mismatch: {key}")
    audio = np.asarray(baseline["audio_ids"])
    charts = np.asarray(baseline["chart_recording_ids"])
    families = np.asarray(baseline["family_ids"])
    require(audio.ndim == charts.ndim == families.ndim == 1 and len(audio) == len(families),
            "Malformed gallery identity arrays")
    require(all(str(family) for family in families), "Every recording must have a nonempty family ID")
    relevance = audio[:, None] == charts[None, :]
    other_relevance = np.asarray(candidate["audio_ids"])[:, None] == np.asarray(candidate["chart_recording_ids"])[None, :]
    require(np.array_equal(relevance, other_relevance), "Relevance matrix/order differs")
    return {"audio": len(audio), "charts": len(charts), "recordings": len(audio),
            "families": len(set(map(str, families)))}


def paired_family_bootstrap(baseline_scores, candidate_scores, audio_ids,
                            chart_recording_ids, family_ids, *, samples=BOOTSTRAP_SAMPLES,
                            seed=BOOTSTRAP_SEED):
    """Paired family-cluster query bootstrap, conditional on unchanged galleries.

    Families are sampled with replacement. Every recording in a selected family
    is included; repeated families repeat their queries. Means retain equal
    recording weight, including the chart-direction within-recording macro mean.
    The same resample is used for both systems and their difference. Candidates
    and ranking/relevance outcomes are never resampled or recomputed.
    """
    require(samples > 0, "Bootstrap samples must be positive")
    baseline_scores, aids, cids = _validated_inputs(baseline_scores, audio_ids, chart_recording_ids)
    candidate_scores, other_aids, other_cids = _validated_inputs(candidate_scores, audio_ids, chart_recording_ids)
    require(aids == other_aids and cids == other_cids, "Bootstrap query identity mismatch")
    require(len(family_ids) == len(aids) and all(str(family) for family in family_ids), "Missing family assignments")
    baseline_ap, _, _, baseline_rr = _query_statistics(baseline_scores, aids, cids)
    candidate_ap, _, _, candidate_rr = _query_statistics(candidate_scores, aids, cids)
    baseline_query = np.column_stack((baseline_ap, baseline_rr, (baseline_ap + baseline_rr) / 2))
    candidate_query = np.column_stack((candidate_ap, candidate_rr, (candidate_ap + candidate_rr) / 2))
    family_names = sorted(set(map(str, family_ids)))
    family_array = np.asarray(family_ids, dtype=str)
    groups = [np.flatnonzero(family_array == family) for family in family_names]
    require(len(groups) >= 2, "At least two query families are required for the paired bootstrap")
    sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
    baseline_sums = np.asarray([baseline_query[group].sum(axis=0) for group in groups])
    candidate_sums = np.asarray([candidate_query[group].sum(axis=0) for group in groups])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(samples, len(groups)))
    denominators = sizes[draws].sum(axis=1, keepdims=True)
    baseline_values = baseline_sums[draws].sum(axis=1) / denominators
    candidate_values = candidate_sums[draws].sum(axis=1) / denominators
    delta_values = candidate_values - baseline_values
    points = {"baseline": baseline_query.mean(axis=0), "candidate": candidate_query.mean(axis=0),
              "candidate_minus_baseline": (candidate_query - baseline_query).mean(axis=0)}
    intervals = {}
    for column, metric in enumerate(BOOTSTRAP_METRICS):
        intervals[metric] = {}
        for name, values in (("baseline", baseline_values), ("candidate", candidate_values),
                             ("candidate_minus_baseline", delta_values)):
            intervals[metric][name] = {"estimate": float(points[name][column]),
                                       "lower_95": float(np.quantile(values[:, column], .025)),
                                       "upper_95": float(np.quantile(values[:, column], .975))}
    return {"samples": samples, "seed": seed, "families": len(groups),
            "resampling": "paired_query_family_clusters_with_fixed_candidate_galleries",
            "interval_method": "percentile_95", "delta_direction": "candidate_minus_baseline",
            "weighting": "equal_recording_weight; chart_MRR_first_averaged_within_recording",
            "intervals": intervals}


def load_verified_run(directory):
    run = Path(directory).resolve()
    config = load_config(run / "config.json")
    require(Path(config["run_dir"]).resolve() == run, "Configuration run_dir differs from requested run")
    verification = json.loads((run / "checkpoint_verification.json").read_text(encoding="utf-8"))
    validation = json.loads((run / "validation_best.json").read_text(encoding="utf-8"))
    environment = json.loads((run / "environment.json").read_text(encoding="utf-8"))
    require(verification["status"] == "passed", "Checkpoint verification has not passed")
    require(not verification["test_evaluation_performed"], "Verification unexpectedly used the test set")
    checkpoint = run / "best.pt"
    checkpoint_hash = sha256_file(checkpoint)
    entry = verification["checkpoints"]["best.pt"]
    require(entry["sha256"] == checkpoint_hash, "Best checkpoint changed after verification")
    require(entry["fresh_validation_matches_saved_metrics_exactly"] and entry["saved_input_hashes_match"],
            "Required checkpoint/validation verification is absent")
    require(validation["split"] == "validation", "Only validation artifacts can be compared here")
    require(Path(validation["checkpoint"]).resolve() == checkpoint, "Validation references another checkpoint")
    require(validation["global_step"] == entry["global_step"], "Validation checkpoint step differs")
    require(validation["selection_pair"] == "A-C", "Checkpoint selector must be A-C")
    require(not validation["provenance"]["smoke_or_diagnostic"]
            and not validation["provenance"]["test_used_for_selection"], "Invalid best-checkpoint provenance")
    require(set(validation["provenance"]["views"]) == set(config["model"]["views"]), "Validation/config views differ")
    scores_path = run / "validation_best_scores.npz"
    with np.load(scores_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(arrays["metadata"].item()))
    require(metadata.get("split") == "validation" and metadata.get("checkpoint_sha256") == checkpoint_hash,
            "Score matrix split or checkpoint fingerprint differs")
    for view in config["model"]["views"]:
        require(bool(arrays[f"available_{view}"].all()), f"Incomplete {view} validation coverage")
    return {"run_dir": str(run), "config": config, "verification": verification,
            "validation": validation, "environment": environment, "arrays": arrays,
            "checkpoint_sha256": checkpoint_hash,
            "artifact_sha256": {name: sha256_file(run / name) for name in
                                ("config.json", "checkpoint_verification.json", "validation_best.json", "validation_best_scores.npz", "environment.json")}}


def checked_pair_metrics(run, pair):
    arrays = run["arrays"]
    matrix = arrays[f"scores_{pair.replace('-', '_')}"]
    metrics = retrieval_metrics(matrix, arrays["audio_ids"], arrays["chart_recording_ids"], arrays["chart_ids"])
    saved = run["validation"]["pairs"][pair]
    require(saved["status"] == "complete", f"Incomplete saved pair: {pair}")
    for key, value in metrics.items():
        require(saved[key] == value, f"Score matrix does not reproduce saved {pair} metrics: {key}")
    return metrics


def metric_deltas(baseline, candidate):
    return {**{direction: {key: candidate[direction][key] - value for key, value in baseline[direction].items()}
               for direction in ("audio_to_chart", "chart_to_audio")},
            "selection_score": candidate["selection_score"] - baseline["selection_score"]}


def compare_runs(baseline_dir, candidate_dir, output):
    baseline, candidate = load_verified_run(baseline_dir), load_verified_run(candidate_dir)
    differences = verify_matched_configs(baseline["config"], candidate["config"])
    counts = verify_identical_galleries(baseline["arrays"], candidate["arrays"])
    baseline_env, candidate_env = baseline["environment"], candidate["environment"]
    require(baseline_env["manifest_sha256"] == candidate_env["manifest_sha256"], "Original dataset/cache fingerprints differ")
    baseline_inputs, candidate_inputs = baseline_env["fourview_input_sha256"], candidate_env["fourview_input_sha256"]
    require(set(baseline_inputs) <= set(candidate_inputs), "Baseline input fingerprints are not a subset of the four-view inputs")
    require(all(value == candidate_inputs[name] for name, value in baseline_inputs.items()), "Shared code/input fingerprint differs")
    for field in ("packages", "torch_cuda", "torch_num_threads"):
        require(baseline_env[field] == candidate_env[field], f"Matched software environment differs: {field}")
    baseline_metrics = checked_pair_metrics(baseline, "A-C")
    comparisons = {}
    for label, candidate_pair in (("primary_A_C_vs_A_C", "A-C"), ("secondary_fused_vs_A_C", "fused")):
        candidate_metrics = checked_pair_metrics(candidate, candidate_pair)
        bootstrap = paired_family_bootstrap(
            baseline["arrays"]["scores_A_C"], candidate["arrays"][f"scores_{candidate_pair.replace('-', '_')}"],
            baseline["arrays"]["audio_ids"], baseline["arrays"]["chart_recording_ids"], baseline["arrays"]["family_ids"],
        )
        comparisons[label] = {"baseline_pair": "A-C", "four_view_pair": candidate_pair,
                              "baseline_metrics": baseline_metrics, "four_view_metrics": candidate_metrics,
                              "four_view_minus_baseline": metric_deltas(baseline_metrics, candidate_metrics),
                              "paired_family_bootstrap": bootstrap}
    run_summaries = {}
    for label, run in (("baseline", baseline), ("four_view", candidate)):
        best = run["verification"]["checkpoints"]["best.pt"]
        run_summaries[label] = {"run_dir": run["run_dir"], "views": run["config"]["model"]["views"],
                                "training_seed": run["config"]["training"]["seed"],
                                "best_epoch_one_based": best["epoch_one_based"],
                                "best_global_step": best["global_step"],
                                "epochs_completed": run["verification"]["epochs_completed"],
                                "stop_reason": run["verification"]["stop_reason"],
                                "checkpoint_selector": "A-C_validation_selection_score",
                                "checkpoint_sha256": run["checkpoint_sha256"],
                                "artifact_sha256": run["artifact_sha256"]}
    id_payload = {key: baseline["arrays"][key].tolist() for key in ID_KEYS}
    report = {"schema": 1, "status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": sha256_file(__file__), "scope": "matched_single_seed_validation_comparison",
              "test_evaluation_performed": False, "training_performed": False, "model_execution_performed": False,
              "metric_units": "fractions; positive deltas favor four_view", "runs": run_summaries,
              "matching_checks": {"config_differences": differences, "identical_gallery_ids_order_families_relevance": True,
                                  "identical_original_manifest_hashes": True, "shared_input_hashes_verified": len(baseline_inputs),
                                  "score_metadata_matches_checkpoint_hashes": True,
                                  "score_matrices_reproduce_saved_full_gallery_metrics": True},
              "gallery": {**counts, **id_payload,
                          "identities_sha256": hashlib.sha256(json.dumps(id_payload, sort_keys=True).encode()).hexdigest()},
              "comparisons": comparisons,
              "interpretation_limits": [
                  "Both checkpoints were selected on this validation cohort; this is not an independent test result.",
                  "Paired intervals describe query-family uncertainty conditional on the selected checkpoints and fixed galleries; they do not include training-seed or checkpoint-selection uncertainty.",
                  "Secondary fused scores use the same four-view A-C-selected best checkpoint and the preconfigured fusion weights; fusion did not select another epoch.",
              ]}
    atomic_json(output, report)
    print(json.dumps({"status": report["status"], "output": str(Path(output).resolve()),
                      "validation_counts": counts,
                      "primary_delta": comparisons["primary_A_C_vs_A_C"]["four_view_minus_baseline"],
                      "secondary_delta": comparisons["secondary_fused_vs_A_C"]["four_view_minus_baseline"]}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", default=str(ROOT / "runs" / "audio_chart_matched_seed20261202"))
    parser.add_argument("--four-view-run", default=str(ROOT / "runs" / "four_view_recovered_seed20261202"))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "matched_ac_vs_four_view_validation.json"))
    args = parser.parse_args()
    compare_runs(args.baseline_run, args.four_view_run, args.output)


if __name__ == "__main__":
    main()
