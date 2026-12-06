"""Frozen, paired bar-shuffle evaluation. Never trains or edits source caches.

Run prepare/evaluate on validation, freeze, then prepare/evaluate on test.
Each completed chart is saved atomically so interrupted evaluation can resume.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "src")]

import numpy as np
import torch

from music_chart.audio import atomic_json, sha256_file
from music_chart.evaluate import move_batch
from fourview.config import load_config
from fourview.data import FourViewDataset, collate_fourview
from fourview.models import FourViewModel
from fourview.provenance import verify_checkpoint_inputs, verify_dataset_views
from fourview.render import render_chart
from fourview.bar_shuffle import prepare_chart, shuffle_chart
from fourview.shuffle_metrics import summarize_rows, write_report, plot_summary

SEEDS = (20261202, 114514, 1919810)
PROTOCOL = {
    "version": "bar_shuffle_v1", "corruption_seed": 20261206,
    "fractions": [0.25, 0.5, 1.0], "variants_per_condition": 10,
    "duplicate_retry_limit": 32, "model_seeds": list(SEEDS),
    "methods": ["two_view", "four_view", "fusion"],
    "precision": "fp32", "tf32": False, "chart_batch_size": 8,
    "tie_tolerance": 1e-6, "identity_score_tolerance": 1e-5,
    "bootstrap_samples": 10000, "bootstrap_seed": 20261206,
    "score": "unscaled_cosine; fusion=(AC+AV+SC+SV)/4; no mean-vector renormalization",
    "selection": "existing best.pt checkpoints selected by previous A-C validation retrieval",
    "eligibility": "complete internal bars, compatible timing region/meter/tempo, no hold crossing either boundary",
    "labels": "reviewed_original versus synthetic_temporal_rearrangement; not expert-confirmed quality labels",
    "test_history": "Existing test partition is training-disjoint; earlier project test analyses exist. Not a newly collected external test.",
    "gate": "engineering checks only; no minimum validation accuracy and no tuning on test scores",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def save_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **values)
    tmp.replace(path)


def implementation_hashes():
    paths = [Path(__file__), ROOT / "fourview/bar_shuffle.py", ROOT / "fourview/shuffle_metrics.py"]
    return {str(p.resolve()): sha256_file(p) for p in paths}


def run_dir(kind, seed):
    name = "audio_chart_matched" if kind == "two_view" else "four_view_recovered"
    return ROOT / "runs" / f"{name}_seed{seed}"


def reference_config():
    return load_config(run_dir("four_view", SEEDS[0]) / "config.json")


def check_test_gate(output):
    gate = read_json(output / "protocol_frozen.json")
    if gate["protocol"] != PROTOCOL or gate["implementation_sha256"] != implementation_hashes():
        raise ValueError("Frozen protocol/code differs; validate the changed implementation before test evaluation")
    path = output / "validation/evaluation.json"
    if gate["validation_evaluation_sha256"] != sha256_file(path):
        raise ValueError("Validation verification changed after protocol freeze")
    report = read_json(path)
    if report["status"] != "passed":
        raise ValueError("Validation gate has not passed")
    verify_validation_artifacts(output, report)
    return gate


def verify_validation_artifacts(output, report):
    for name in ("scores", "summary", "candidates"):
        if sha256_file(output / "validation" / f"{name}.json") != report[f"{name}_sha256"]:
            raise ValueError(f"Validation {name} artifact changed")
    for item in report["checkpoint_provenance"].values():
        if sha256_file(item["checkpoint"]) != item["sha256"]:
            raise ValueError("A frozen checkpoint changed since validation")


def prepare(output, split):
    if split == "test":
        check_test_gate(output)
    directory = output / split
    manifest_path = directory / "candidates.json"
    if manifest_path.exists():
        verify_candidates(output, split)
        print(f"{split}: verified existing candidate manifest", flush=True)
        return
    config = reference_config()
    dataset = FourViewDataset(config, split)
    manifest = {"protocol": PROTOCOL, "created_utc": now(), "split": split,
                "transformation_sha256": sha256_file(ROOT / "fourview/bar_shuffle.py"),
                "charts": [], "inputs_sha256": {}, "counts": {}}
    processed = Path(config["data"]["processed_dir"])
    for name in ("recordings.jsonl", "charts.jsonl", "split_manifest.json"):
        path = processed / name
        manifest["inputs_sha256"][str(path)] = sha256_file(path)
    for record in dataset.recordings:
        rid = record["recording_id"]
        for path in (Path(config["data"]["audio_cache_dir"]) / f"{rid}.npz",
                     Path(config["data"]["view_cache_dir"]) / "scores" / f"{rid}.npz"):
            manifest["inputs_sha256"][str(path)] = sha256_file(path)
    for index, chart in enumerate(dataset.charts):
        cid = chart["chart_id"]
        source = Path(chart["chart_cache_path"])
        if not source.is_absolute():
            source = processed / source
        manifest["inputs_sha256"][str(source)] = sha256_file(source)
        arrays = read_npz(source)
        prepared = prepare_chart(arrays)
        rebuilt = prepared.original_arrays
        original_image, _ = render_chart(rebuilt, dataset.render_config)
        source_image = dataset._images(cid)
        if not np.array_equal(original_image, source_image):
            raise ValueError(f"Rebuilt original image differs from cached original: {cid}")
        folder = directory / "candidates" / cid
        original_path = folder / "original.npz"
        save_npz(original_path, **rebuilt)
        item = {"chart_id": cid, "recording_id": chart["recording_id"],
                "family_id": chart["split_group_id"], "original": str(original_path.resolve()),
                "original_sha256": sha256_file(original_path), "original_render_matches_source": True,
                "variants": [], "skipped": []}
        for fraction in PROTOCOL["fractions"]:
            condition = str(round(100 * fraction))
            seen = set()
            for repetition in range(PROTOCOL["variants_per_condition"]):
                accepted = False
                for retry in range(PROTOCOL["duplicate_retry_limit"]):
                    token = f"{PROTOCOL['corruption_seed']}:{cid}:{condition}:{repetition}:{retry}"
                    seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little")
                    transformed, audit = shuffle_chart(prepared, fraction, seed)
                    if transformed is None:
                        break
                    content_hash = hashlib.sha256(np.ascontiguousarray(transformed["notes"]).tobytes()).hexdigest()
                    if content_hash not in seen:
                        accepted = True
                        break
                if not accepted:
                    item["skipped"].append({"condition": condition, "repetition": repetition,
                                            "reason": "no_unique_valid_variant", "last_audit": audit})
                    continue
                seen.add(content_hash)
                vid = f"p{condition}_{repetition:02d}"
                path = folder / f"{vid}.npz"
                # Rendering validates carry states for every generated candidate.
                _, render_audit = render_chart(transformed, dataset.render_config)
                save_npz(path, **transformed)
                item["variants"].append({"variant_id": vid, "condition": condition,
                    "fraction": fraction, "seed": seed, "path": str(path.resolve()),
                    "sha256": sha256_file(path), "notes_sha256": content_hash,
                    "audit": audit, "render_audit": render_audit})
        manifest["charts"].append(item)
        print(f"{split} prepare {index+1}/{len(dataset.charts)} {cid}: {len(item['variants'])} variants", flush=True)
        atomic_json(directory / "progress.json", {"phase": "prepare", "split": split,
                    "done": index+1, "total": len(dataset.charts), "updated_utc": now()})
    manifest["counts"] = {"source_charts": len(dataset.charts), "source_recordings": len(dataset.recordings),
        "source_families": len({r["split_group_id"] for r in dataset.recordings}),
        "eligible_charts": sum(bool(c["variants"]) for c in manifest["charts"]),
        "variants": sum(len(c["variants"]) for c in manifest["charts"]),
        "by_condition": dict(Counter(v["condition"] for c in manifest["charts"] for v in c["variants"]))}
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest["counts"]), flush=True)


def verify_candidates(output, split):
    manifest = read_json(output / split / "candidates.json")
    if manifest["protocol"] != PROTOCOL or manifest["split"] != split:
        raise ValueError("Candidate manifest protocol/split mismatch")
    if manifest["transformation_sha256"] != sha256_file(ROOT / "fourview/bar_shuffle.py"):
        raise ValueError("Transformation implementation changed since candidate generation")
    for path, expected in manifest["inputs_sha256"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"Source input changed: {path}")
    for item in manifest["charts"]:
        if sha256_file(item["original"]) != item["original_sha256"]:
            raise ValueError("Original candidate changed")
        original_content = canonical_note_key(read_npz(item["original"])["notes"])
        seen_content = {}
        for variant in item["variants"]:
            if sha256_file(variant["path"]) != variant["sha256"]:
                raise ValueError("Shuffled candidate changed")
            content = canonical_note_key(read_npz(variant["path"])["notes"])
            seen = seen_content.setdefault(variant["condition"], set())
            if content == original_content or content in seen:
                raise ValueError("Canonical content-identical or duplicate candidate")
            seen.add(content)
    return manifest


def canonical_note_key(notes):
    """Equality audit only: ignore simultaneous ordering and <1ns float noise."""
    rows = sorted(tuple(row) for row in np.round(np.asarray(notes), 6).tolist())
    return digest_json(rows)


def load_models(split, device):
    models, datasets, provenance = {}, {}, {}
    for seed in SEEDS:
        for kind in ("two_view", "four_view"):
            directory = run_dir(kind, seed)
            path = directory / "best.pt"
            verification = read_json(directory / "checkpoint_verification.json")
            digest = sha256_file(path)
            if verification["status"] != "passed" or verification["checkpoints"]["best.pt"]["sha256"] != digest:
                raise ValueError(f"Checkpoint verification/hash failed: {path}")
            state = torch.load(path, map_location="cpu", weights_only=False)
            config = load_config(directory / "config.json")
            if config != state["config"]:
                raise ValueError("Saved configuration differs from checkpoint")
            if state["provenance"].get("smoke_or_diagnostic") or state["provenance"].get("test_used_for_selection"):
                raise ValueError("Invalid checkpoint provenance")
            verify_checkpoint_inputs(state["environment"])
            dataset = FourViewDataset(config, split)
            verify_dataset_views(dataset, state["environment"])
            model = FourViewModel(config["model"])
            model.load_state_dict(state["model"], strict=True)
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("Nonfinite checkpoint parameter")
            model.eval().requires_grad_(False).to(device)
            key = f"{kind}_{seed}"
            models[key], datasets[key] = model, dataset
            provenance[key] = {"checkpoint": str(path.resolve()), "sha256": digest,
                "global_step": int(state["global_step"]), "views": list(model.views),
                "strict_load": True, "checkpoint_inputs_verified": True}
            del state
            print(f"Loaded frozen {key}", flush=True)
    return models, datasets, provenance


def normalize(values):
    values = values.float().cpu().numpy()
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norms <= 0):
        raise ValueError("Invalid embedding")
    return (values / norms).astype(np.float64)


def chart_sample(arrays, item, render_config):
    return {"chart": arrays, "bar_images": render_chart(arrays, render_config)[0],
        "audio_features": np.zeros((1, 768), np.float32), "audio_times": np.zeros(1, np.float32),
        "recording_id": item["recording_id"], "chart_id": item["chart_id"],
        "split_group_id": item["family_id"]}


def score_views(music, chart):
    ac = float(music["A"] @ chart["C"])
    result = {"direct": ac}
    if "S" in music and "V" in chart:
        result["fusion"] = float(sum(music[m] @ chart[c] for m in ("A", "S") for c in ("C", "V")) / 4)
        compact = ((music["A"] + music["S"]) / 2) @ ((chart["C"] + chart["V"]) / 2)
        if not np.isclose(result["fusion"], compact, atol=1e-12, rtol=0):
            raise ValueError("Fusion identity failed")
    return result


def validate_chart_result(saved, item):
    expected = {(seed, method, v["condition"], v["variant_id"])
                for seed in SEEDS for method in PROTOCOL["methods"] for v in item["variants"]}
    actual = [(r["seed"], r["method"], r["condition"], r["variant_id"]) for r in saved["rows"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete or mismatched per-chart score cache")
    for row in saved["rows"]:
        if any(row[k] != item[k] for k in ("chart_id", "recording_id", "family_id")):
            raise ValueError("Cached chart identity mismatch")
        if not np.isfinite([row["original_score"], row["shuffled_score"]]).all():
            raise ValueError("Nonfinite cached score")
    controls = saved["identity_absolute_score_errors"]
    expected_controls = {f"{m}_{s}" for m in PROTOCOL["methods"] for s in SEEDS}
    if set(controls) != expected_controls:
        raise ValueError("Incomplete identity controls")
    if any(not np.isfinite(v) or not 0 <= v <= PROTOCOL["identity_score_tolerance"] for v in controls.values()):
        raise ValueError("Cached identity control failed")


def evaluate(output, split, device):
    if split == "test":
        check_test_gate(output)
    started = time.monotonic()
    directory = output / split
    manifest = verify_candidates(output, split)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models, datasets, provenance = load_models(split, device)
    if split == "test" and provenance != read_json(output / "validation/evaluation.json")["checkpoint_provenance"]:
        raise ValueError("Test models differ from the frozen validation models")
    initial_implementation = implementation_hashes()
    signature = digest_json({"protocol": PROTOCOL, "implementation": initial_implementation,
        "candidates_sha256": sha256_file(directory / "candidates.json"), "checkpoints": provenance,
        "torch": torch.__version__, "device": device})
    reference = datasets[f"four_view_{SEEDS[0]}"]
    music_dir = directory / "music_embeddings"
    music_vectors = {}
    with torch.inference_mode():
        for index, recording in enumerate(reference.recordings):
            rid = recording["recording_id"]
            path = music_dir / f"{rid}.npz"
            if path.exists():
                cached = read_npz(path)
                if str(cached.pop("signature").item()) != signature:
                    raise ValueError("Stale music embedding cache; use a separate benchmark directory")
            else:
                sample = reference.load_pair(rid)
                if not sample.get("score_available", False):
                    raise ValueError("This complete-four-view protocol requires available S")
                sample.pop("bar_images", None)
                batch = move_batch(collate_fourview([sample]), device)
                cached = {}
                for key, model in models.items():
                    for view, values in model.encode_music(batch).items():
                        cached[f"{key}__{view}"] = normalize(values)[0]
                save_npz(path, signature=np.array(signature), **cached)
                del batch
            music_vectors[rid] = cached
            expected_keys = {f"{key}__{view}" for key, model in models.items() for view in model.views if view in ("A", "S")}
            if set(cached) != expected_keys:
                raise ValueError("Incomplete cached music views")
            for values in cached.values():
                if values.shape != (256,) or not np.isfinite(values).all() or not np.isclose(np.linalg.norm(values), 1, atol=5e-6, rtol=0):
                    raise ValueError("Invalid cached music embedding")
            if (index+1) % 10 == 0 or index+1 == len(reference.recordings):
                print(f"{split} music {index+1}/{len(reference.recordings)}", flush=True)
        all_rows, controls = [], []
        for index, item in enumerate(manifest["charts"]):
            result_path = directory / "chart_scores" / f"{item['chart_id']}.json"
            if result_path.exists():
                saved = read_json(result_path)
                if saved["signature"] != signature:
                    raise ValueError("Stale chart-score cache; use a separate benchmark directory")
            else:
                original = read_npz(item["original"])
                arrays = [original] + [read_npz(v["path"]) for v in item["variants"]] + [original]
                vectors = {key: {} for key in models}
                for start in range(0, len(arrays), PROTOCOL["chart_batch_size"]):
                    samples = [chart_sample(a, item, reference.render_config) for a in arrays[start:start+PROTOCOL["chart_batch_size"]]]
                    batch = move_batch(collate_fourview(samples), device)
                    for key, model in models.items():
                        for view, values in model.encode_chart(batch).items():
                            vectors[key].setdefault(view, []).append(normalize(values))
                    del batch, samples
                rows, identity_errors = [], {}
                for key, views in vectors.items():
                    kind, seed_text = key.rsplit("_", 1)
                    views = {v: np.concatenate(parts) for v, parts in views.items()}
                    music = {v: music_vectors[item["recording_id"]][f"{key}__{v}"] for v in ("A", "S") if f"{key}__{v}" in music_vectors[item["recording_id"]]}
                    scores = [score_views(music, {v: a[i] for v, a in views.items()}) for i in range(len(arrays))]
                    for score_name in scores[0]:
                        method = "fusion" if score_name == "fusion" else kind
                        identity_errors[f"{method}_{seed_text}"] = abs(scores[0][score_name] - scores[-1][score_name])
                        for vi, variant in enumerate(item["variants"], 1):
                            rows.append({"split": split, "seed": int(seed_text), "method": method,
                                "chart_id": item["chart_id"], "recording_id": item["recording_id"], "family_id": item["family_id"],
                                "condition": variant["condition"], "variant_id": variant["variant_id"],
                                "original_score": scores[0][score_name], "shuffled_score": scores[vi][score_name],
                                "actual_changed_fraction": variant["audit"]["actual_changed_fraction"]})
                if max(identity_errors.values(), default=0) > PROTOCOL["identity_score_tolerance"]:
                    raise ValueError(f"Identity score control failed: {item['chart_id']}: {identity_errors}")
                saved = {"signature": signature, "chart_id": item["chart_id"], "rows": rows,
                         "identity_absolute_score_errors": identity_errors}
                atomic_json(result_path, saved)
            validate_chart_result(saved, item)
            all_rows.extend(saved["rows"])
            controls.append(saved["identity_absolute_score_errors"])
            print(f"{split} score {index+1}/{len(manifest['charts'])} {item['chart_id']}", flush=True)
            atomic_json(directory / "progress.json", {"phase": "evaluate", "split": split, "done": index+1,
                "total": len(manifest["charts"]), "elapsed_seconds": time.monotonic()-started, "updated_utc": now()})
    summary = summarize_rows(all_rows, bootstrap_samples=PROTOCOL["bootstrap_samples"],
        bootstrap_seed=PROTOCOL["bootstrap_seed"], tie_tolerance=PROTOCOL["tie_tolerance"])
    atomic_json(directory / "scores.json", all_rows)
    atomic_json(directory / "summary.json", summary)
    write_report(summary, directory / "results.md")
    plot_summary(summary, directory / "results")
    if implementation_hashes() != initial_implementation:
        raise ValueError("Implementation changed while evaluation was running")
    verification = {"status": "passed", "split": split, "signature": signature, "protocol": PROTOCOL,
        "implementation_sha256": implementation_hashes(), "checkpoint_provenance": provenance,
        "counts": manifest["counts"], "score_rows": len(all_rows), "training_performed": False,
        "original_image_identity_all_passed": True, "all_source_and_candidate_hashes_verified": True,
        "identity_max_absolute_score_error": max((v for row in controls for v in row.values()), default=0),
        "elapsed_seconds": time.monotonic()-started, "finished_utc": now(),
        "candidates_sha256": sha256_file(directory / "candidates.json"),
        "scores_sha256": sha256_file(directory / "scores.json"), "summary_sha256": sha256_file(directory / "summary.json")}
    atomic_json(directory / "evaluation.json", verification)
    atomic_json(directory / "progress.json", {"phase": "complete", "status": "passed", "split": split,
        "done": len(manifest["charts"]), "total": len(manifest["charts"]),
        "elapsed_seconds": time.monotonic()-started, "updated_utc": now()})
    print(json.dumps(verification, indent=2), flush=True)


def freeze(output):
    verification_path = output / "validation/evaluation.json"
    report = read_json(verification_path)
    if report["status"] != "passed" or report["protocol"] != PROTOCOL:
        raise ValueError("Full validation pipeline has not passed")
    if report["implementation_sha256"] != implementation_hashes():
        raise ValueError("Implementation changed since validation")
    verify_validation_artifacts(output, report)
    if report["counts"]["source_charts"] != 100:
        raise ValueError("Expected the complete existing validation cohort")
    tests = ["four_view/tests/test_bar_shuffle.py", "four_view/tests/test_shuffle_metrics.py",
             "four_view/tests/test_bar_shuffle_runner.py", "four_view/tests/test_render.py",
             "four_view/tests/test_models.py", "four_view/tests/test_data.py"]
    test_temp = output / "test_tmp" / f"run_{time.time_ns()}"
    test_temp.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--basetemp", str(test_temp), *tests], cwd=ROOT.parent,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    (output / "verification_tests.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    print(result.stdout + result.stderr, flush=True)
    if result.returncode:
        raise ValueError("Verification tests failed")
    gate = {"frozen_utc": now(), "protocol": PROTOCOL, "implementation_sha256": implementation_hashes(),
            "validation_evaluation_sha256": sha256_file(verification_path),
            "verification_tests_sha256": sha256_file(output / "verification_tests.txt"),
            "validation_accuracy_used_as_gate": False}
    existing = output / "protocol_frozen.json"
    if existing.exists():
        check_test_gate(output)
    else:
        atomic_json(existing, gate)
    print("Validation checks passed; protocol frozen for test evaluation.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "evaluate", "freeze"])
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/bar_shuffle_v1")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        prepare(args.output, args.split)
    elif args.command == "evaluate":
        evaluate(args.output, args.split, args.device)
    else:
        freeze(args.output)


if __name__ == "__main__":
    main()
