"""Reproduce published song-level metrics from the bundled frozen scores.

Run from any directory with Python 3.10+ and NumPy installed:
    python scripts/reproduce_results.py

This verifies the public export hashes, recomputes retrieval and all benchmark
summaries, and compares them with the published reference values. It performs
no model training or inference and does not need audio, charts or checkpoints.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "four_view"))
from fourview.song_benchmark import summarize_generators, summarize_perturbations
from fourview.song_retrieval import song_retrieval_metrics, summarize_seeds

SEEDS = (20261202, 114514, 1919810)
METHODS = ("two_view", "four_view", "fusion")
TRACKS = ("temporal_validation", "temporal_test", "lanes_validation", "lanes_test", "generated_test",
          "hand_bias_validation", "hand_bias_test")
MANIFEST = "experiments/provenance/export_manifest.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def public_path(root, name):
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and ".." not in relative.parts and ":" not in name,
            f"Invalid public relative path: {name}")
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f"Public path escapes repository: {name}")
    return path


def verify_export(root, required=()):
    root = Path(root).resolve()
    manifest = read_json(root / MANIFEST)
    files = manifest["public_files"]
    require(set(required) <= set(files), "A required input is absent from the public export manifest")
    for name, record in sorted(files.items()):
        path = public_path(root, name)
        require(path.is_file(), f"Missing exported file: {name}")
        require(path.stat().st_size == record["bytes"], f"Exported byte count differs: {name}")
        require(sha256(path) == record["sha256"], f"Exported SHA-256 differs: {name}")
    return {"public_files_verified": len(files), "manifest_sha256": sha256(root / MANIFEST)}


def chart_registry(root):
    rows = read_jsonl(Path(root) / "data/ranked_charts.jsonl")
    charts, audio, beatmaps = {}, {}, set()
    for row in rows:
        cid, rid, sid = row["chart_id"], row["audio_file_id"], row["song_id"]
        require(cid not in charts, f"Duplicate ranked chart identity: {cid}")
        require(isinstance(row["beatmap_id"], int) and row["beatmap_id"] > 0, "Invalid BeatmapID")
        require(row["beatmap_id"] not in beatmaps, "Duplicate BeatmapID")
        beatmaps.add(row["beatmap_id"])
        require(row["split"] in ("train", "validation", "test"), "Unknown data split")
        require(isinstance(sid, str) and sid.startswith("song_"), "Invalid public song identity")
        require(audio.setdefault(rid, (sid, row["split"])) == (sid, row["split"]),
                "An audio file changes song or split")
        charts[cid] = row
    require(len(charts) == 1067 and len(audio) == 794 and len({x[0] for x in audio.values()}) == 780,
            "Ranked corpus count differs from the published cohort")
    require(sorted(beatmaps) == sorted(map(int, (Path(root) / "data/beatmap_ids.txt").read_text().split())),
            "BeatmapID list differs from ranked chart registry")
    song_splits = {}
    for sid, split in audio.values():
        require(song_splits.setdefault(sid, split) == split, "A song crosses data partitions")
    return charts, audio


def validate_score_identity(rows, charts, audio, split, generated=False):
    require(rows, "Empty benchmark score rows")
    for row in rows:
        rid, sid = row["recording_id"], row.get("song_id", row.get("family_id"))
        require("family_id" not in row or row["family_id"] == sid, "Conflicting song identity fields")
        require(rid in audio and audio[rid] == (sid, split), "Benchmark audio-song or split mismatch")
        if not generated or row["source"] == "ranked":
            require(row["chart_id"] in charts, "Unknown ranked chart in benchmark scores")
            chart = charts[row["chart_id"]]
            require((chart["audio_file_id"], chart["song_id"], chart["split"]) == (rid, sid, split),
                    "Benchmark chart pairing differs from the ranked registry")
    require({row["seed"] for row in rows} == set(SEEDS), "Benchmark seed cohort mismatch")
    require({row["method"] for row in rows} == set(METHODS), "Benchmark method cohort mismatch")


def validate_retrieval_identity(arrays, charts, audio, split):
    aids = list(map(str, arrays["audio_ids"]))
    cids = list(map(str, arrays["chart_ids"]))
    rids = list(map(str, arrays["chart_recording_ids"]))
    sids = list(map(str, arrays["family_ids"]))
    expected_audio = {rid for rid, (_, selected) in audio.items() if selected == split}
    expected_charts = {cid for cid, row in charts.items() if row["split"] == split}
    require(len(aids) == len(set(aids)) and set(aids) == expected_audio, "Retrieval audio gallery mismatch")
    require(len(cids) == len(set(cids)) and set(cids) == expected_charts, "Retrieval chart gallery mismatch")
    require(len(sids) == len(aids) and len(rids) == len(cids), "Retrieval identity array length mismatch")
    for rid, sid in zip(aids, sids):
        require(audio[rid] == (sid, split), "Retrieval audio-song identity mismatch")
    for cid, rid in zip(cids, rids):
        require(charts[cid]["audio_file_id"] == rid, "Retrieval chart/audio pairing mismatch")


def compare_values(actual, reference, label="result", tolerance=1e-12, stats=None):
    """Check every computed field while allowing archive-only provenance fields."""
    stats = stats if stats is not None else {"numeric_checks": 0, "identity_checks": 0, "maximum_absolute_difference": 0.}
    if isinstance(actual, dict):
        require(isinstance(reference, dict), f"Reference object missing: {label}")
        require(set(actual) <= set(reference), f"Reference fields missing: {label}/{set(actual) - set(reference)}")
        for key, value in actual.items():
            compare_values(value, reference[key], f"{label}/{key}", tolerance, stats)
    elif isinstance(actual, list):
        require(isinstance(reference, list) and len(actual) == len(reference), f"Reference list mismatch: {label}")
        for index, (value, expected) in enumerate(zip(actual, reference)):
            compare_values(value, expected, f"{label}/{index}", tolerance, stats)
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        require(isinstance(reference, (int, float)) and not isinstance(reference, bool), f"Reference number missing: {label}")
        require(math.isfinite(actual) and math.isfinite(reference), f"Nonfinite number: {label}")
        difference = abs(actual - reference)
        require(difference <= tolerance, f"Numerical mismatch: {label}: {actual} versus {reference}")
        stats["numeric_checks"] += 1
        stats["maximum_absolute_difference"] = max(stats["maximum_absolute_difference"], difference)
    else:
        require(actual == reference, f"Reference identity/value mismatch: {label}: {actual!r} versus {reference!r}")
        stats["identity_checks"] += 1
    return stats


def required_inputs():
    names = ["data/ranked_charts.jsonl", "data/beatmap_ids.txt", "results/reference/retrieval.json",
             "results/reference/retrieval_paired_differences.json"]
    names += [f"data/scores/{track}.json.gz" for track in TRACKS]
    names += [f"results/reference/{track}.json" for track in TRACKS]
    names += [f"data/retrieval/{split}/{model}_seed{seed}.npz" for split in ("validation", "test")
              for seed in SEEDS for model in ("two_view", "four_view")]
    return names


def retrieval_differences(retrieval):
    def summarize(values):
        array = np.asarray(list(values.values()), dtype=np.float64)
        return {"per_seed": values, "mean": float(array.mean()), "sample_sd": float(array.std(ddof=1)),
                "minimum": float(array.min()), "maximum": float(array.max()),
                "positive_seeds": int((array > 0).sum()), "n_seeds": len(array)}
    result = {"direction": "method minus two_view within each matched seed", "units": "fraction",
              "no_checkpoint_selection_or_fitting": True, "splits": {}}
    for split, item in retrieval["splits"].items():
        result["splits"][split] = {}
        seeds = item["per_seed"]
        for method in ("four_view", "fusion"):
            values = {"Q": summarize({seed: row[method]["metrics"]["Q"] - row["two_view"]["metrics"]["Q"]
                                       for seed, row in seeds.items()})}
            for direction in ("song_to_chart", "chart_to_song"):
                values[direction] = {}
                for metric in next(iter(seeds.values()))[method]["metrics"][direction]:
                    values[direction][metric] = summarize({
                        seed: row[method]["metrics"][direction][metric] - row["two_view"]["metrics"][direction][metric]
                        for seed, row in seeds.items()})
            result["splits"][split][method] = values
    return result


def reproduce(root=ROOT, output=None):
    root = Path(root).resolve()
    output = root / "results/recomputed" if output is None else Path(output).resolve()
    require(output.is_relative_to(root / "results") and not output.is_relative_to(root / "results/reference"),
            "Recomputed output must be a separate directory beneath results/")
    integrity = verify_export(root, required_inputs())
    charts, audio = chart_registry(root)
    stats = {"numeric_checks": 0, "identity_checks": 0, "maximum_absolute_difference": 0.}
    reports = {}
    for track in TRACKS:
        with gzip.open(root / f"data/scores/{track}.json.gz", "rt", encoding="utf-8") as stream:
            rows = json.load(stream)
        split = "validation" if track.endswith("validation") else "test"
        generated = track == "generated_test"
        validate_score_identity(rows, charts, audio, split, generated)
        # Public exports use song_id. The preserved historical scoring modules
        # accept the earlier field name, so adapt only the in-memory input key.
        for row in rows:
            if "song_id" in row:
                row["family_id"] = row.pop("song_id")
        fn = summarize_generators if generated else summarize_perturbations
        reports[track] = fn(rows, bootstrap_samples=10000, bootstrap_seed=20261206, tie_tolerance=1e-6)
        compare_values(reports[track], read_json(root / f"results/reference/{track}.json"), track, stats=stats)
        print(f"Verified {track}", flush=True)

    retrieval = {"splits": {}}
    for split in ("validation", "test"):
        item = {"per_seed": {}}
        for seed in SEEDS:
            row = {}
            for model in ("two_view", "four_view"):
                path = root / f"data/retrieval/{split}/{model}_seed{seed}.npz"
                with np.load(path, allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                validate_retrieval_identity(arrays, charts, audio, split)
                pairs = [(model, "scores_A_C")]
                if model == "four_view":
                    pairs.append(("fusion", "scores_fused"))
                for method, key in pairs:
                    row[method], _ = song_retrieval_metrics(
                        arrays[key], arrays["audio_ids"], arrays["chart_ids"],
                        arrays["chart_recording_ids"], arrays["family_ids"])
            item["per_seed"][str(seed)] = row
        item["counts"] = item["per_seed"][str(SEEDS[0])]["two_view"]["counts"]
        item["across_seeds"] = {m: summarize_seeds([item["per_seed"][str(seed)][m] for seed in SEEDS]) for m in METHODS}
        retrieval["splits"][split] = item
    compare_values(retrieval, read_json(root / "results/reference/retrieval.json"), "retrieval", stats=stats)
    reports["retrieval"] = retrieval
    pairs = retrieval_differences(retrieval)
    compare_values(pairs, read_json(root / "results/reference/retrieval_paired_differences.json"),
                   "retrieval_paired_differences", stats=stats)
    reports["retrieval_paired_differences"] = pairs
    print("Verified validation and test retrieval", flush=True)
    for name, report in reports.items():
        write_json(output / f"{name}.json", report)
    result = {"status": "passed", **integrity, **stats, "absolute_tolerance": 1e-12,
              "bootstrap_samples": 10000, "bootstrap_seed": 20261206,
              "seeds": list(SEEDS), "numpy_version": np.__version__,
              "model_inference_performed": False, "model_training_performed": False,
              "checkpoint_reselection_performed": False,
              "implementation_sha256": {str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in
                  [root/"scripts/reproduce_results.py", root/"four_view/fourview/song_retrieval.py",
                   root/"four_view/fourview/song_benchmark.py", root/"four_view/fourview/shuffle_metrics.py",
                   root/"four_view/fourview/generated_metrics.py"]}}
    write_json(output / "verification.json", result)
    print(f"PASS: {stats['numeric_checks']:,} numerical comparisons. Maximum difference "
          f"{stats['maximum_absolute_difference']:.3g}. Results: {output}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional output directory beneath this repository's results/")
    args = parser.parse_args()
    reproduce(output=args.output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, KeyError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
