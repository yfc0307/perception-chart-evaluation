"""Frozen left-hand concentration diagnostic with validation-before-test checks.

The candidate retains all event times and note durations. One deterministic
candidate is kept per chart, including unchanged cases. No score tunes the
transformation. The experiment audits pattern and playing-demand sensitivity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import time

import run_bar_shuffle_benchmark as base
import run_quality_extensions as previous
import numpy as np
import torch

from fourview.bar_shuffle import prepare_chart
from fourview.hand_bias import transform_chart
from fourview.song_benchmark import summarize_perturbations

ROOT = base.ROOT
PARENT = previous.PARENT
DEFAULT_OUTPUT = ROOT / "artifacts/hand_bias_v1"
CONDITION = "left_hand_bias"
PROTOCOL = {
    "version": "hand_bias_v1", "condition": CONDITION,
    "direction": "left_only_lanes_0_and_1",
    "transformation": "globally maximize left-hand onset count under collision-free lane occupancy",
    "secondary_objective": "minimize changed lane assignments then changes of lane index within a hand",
    "candidate_selection": "one deterministic candidate per original including unchanged outcomes",
    "scope": "whole chart including holds crossing bars, same original cohorts as previous diagnostics",
    "labels": "original versus concentrated left-hand demand, not independently verified quality labels",
    "model_seeds": list(base.SEEDS), "methods": ["two_view", "four_view", "fusion"],
    "precision": "fp32", "tf32": False, "chart_batch_size": 3,
    "tie_tolerance": 1e-6, "identity_tolerance": 1e-5,
    "bootstrap_samples": 10000, "bootstrap_seed": 20261206,
    "weighting": "charts within audio file, audio files within song, equal songs",
    "gate": "structural and numerical validation only, no minimum preference rate",
    "test_status": "exploratory extension after previous test analyses, no retraining or selection",
}
DESCRIPTORS = ("original_left_onset_share", "candidate_left_onset_share", "left_onset_share_increase",
               "original_left_hold_duration_share", "candidate_left_hold_duration_share",
               "actual_changed_note_fraction", "actual_changed_fraction")


def code_hashes():
    paths = [Path(__file__), ROOT / "fourview/hand_bias.py", ROOT / "fourview/song_benchmark.py",
             ROOT / "fourview/render.py", ROOT / "scripts/run_quality_extensions.py"]
    return {**base.implementation_hashes(), **{str(p.resolve()): base.sha256_file(p) for p in paths}}


def require(value, message):
    if not value:
        raise ValueError(message)


def check_gate(output):
    gate = base.read_json(output / "protocol_frozen.json")
    require(gate["protocol"] == PROTOCOL and gate["implementation_sha256"] == code_hashes(), "Frozen hand-bias protocol/code changed")
    for filename, digest in gate["validation_sha256"].items():
        require(base.sha256_file(output / "validation" / filename) == digest, f"Frozen validation artifact changed: {filename}")
    return gate


def verify_inputs(item):
    for path, digest in [(item["original"], item["original_sha256"]),
                         (item["variants"][0]["path"], item["variants"][0]["sha256"])]:
        require(base.sha256_file(path) == digest, f"Candidate input changed: {path}")


def verify_manifest(output, split):
    manifest = base.read_json(output / split / "manifest.json")
    require(manifest["protocol"] == PROTOCOL and manifest["implementation_sha256"] == code_hashes(), "Candidate protocol/code mismatch")
    source = base.read_json(PARENT / split / "candidates.json")
    expected = {(c["chart_id"], c["recording_id"], c["family_id"]) for c in source["charts"] if c["variants"]}
    actual = {(c["chart_id"], c["recording_id"], c["family_id"]) for c in manifest["entries"]}
    require(actual == expected and len(actual) == len(manifest["entries"]), "Original cohort changed")
    for item in manifest["entries"]:
        require(len(item["variants"]) == 1 and item["variants"][0]["condition"] == CONDITION, "Expected one left-bias candidate")
        verify_inputs(item)
    return manifest


def descriptor_summary(entries):
    result = {}
    for key in DESCRIPTORS:
        files, identities = defaultdict(list), {}
        for item in entries:
            value = item["variants"][0]["audit"][key]
            if value is not None:
                files[item["recording_id"]].append(float(value))
                identities[item["recording_id"]] = item["family_id"]
        songs = defaultdict(list)
        for rid, values in files.items():
            songs[identities[rid]].append(float(np.mean(values)))
        values = [float(np.mean(v)) for v in songs.values()]
        result[key] = {"song_macro_mean": float(np.mean(values)) if values else None,
                       "songs_with_value": len(values), "audio_files_with_value": len(files),
                       "charts_with_value": sum(map(len, files.values()))}
    return result


def prepare(output, split):
    if split == "test":
        check_gate(output)
    parent = previous.verify_parent(split)
    directory = output / split
    if (directory / "manifest.json").exists():
        verify_manifest(output, split)
        print(f"Verified existing {split} candidates", flush=True)
        return
    original_items = [c for c in base.read_json(PARENT / split / "candidates.json")["charts"] if c["variants"]]
    manifest = {"protocol": PROTOCOL, "split": split, "created_utc": base.now(),
                "implementation_sha256": code_hashes(), "parent_candidates_sha256": parent["candidates_sha256"],
                "parent_evaluation_sha256": base.sha256_file(PARENT / split / "evaluation.json"), "entries": []}
    for index, item in enumerate(original_items):
        require(base.sha256_file(item["original"]) == item["original_sha256"], "Original chart changed")
        original = base.read_npz(item["original"])
        candidate, audit = transform_chart(prepare_chart(original))
        require(candidate is not None and audit["status"] in ("ok", "unchanged"), "Missing deterministic candidate")
        require(audit["candidate_left_onset_share"] >= audit["original_left_onset_share"], "Left concentration decreased")
        base.render_chart(candidate)
        path = directory / "charts" / item["chart_id"] / "left_hand_bias.npz"
        base.save_npz(path, **candidate)
        entry = {k: item[k] for k in ("chart_id", "recording_id", "family_id", "original", "original_sha256")}
        entry["variants"] = [{"condition": CONDITION, "variant_id": CONDITION, "path": str(path.resolve()),
                              "sha256": base.sha256_file(path), "audit": audit}]
        manifest["entries"].append(entry)
        base.atomic_json(directory / "progress.json", {"phase": "prepare", "done": index+1, "total": len(original_items), "updated_utc": base.now()})
        print(f"{split} prepared {index+1}/{len(original_items)}", flush=True)
    manifest["counts"] = {"charts": len(original_items), "audio_files": len({c["recording_id"] for c in original_items}),
                          "songs": len({c["family_id"] for c in original_items}), "candidates": len(original_items),
                          "unchanged_candidates": sum(e["variants"][0]["audit"]["status"] == "unchanged" for e in manifest["entries"])}
    manifest["descriptors"] = descriptor_summary(manifest["entries"])
    base.atomic_json(directory / "manifest.json", manifest)
    verify_manifest(output, split)


def validate_scored(saved, item):
    previous.verify_scored_entry(saved, item, "lanes")
    require(all(row["condition"] == CONDITION and row["variant_id"] == CONDITION for row in saved["rows"]), "Unexpected score condition")
    for row in saved["rows"]:
        for key in ("actual_changed_fraction", "actual_changed_note_fraction"):
            require(row[key] == item["variants"][0]["audit"][key], "Score descriptor differs from candidate")


def encode_chart_arrays(arrays, item, models, music, device):
    batch = base.move_batch(base.collate_fourview([base.chart_sample(a, item, {"height": 256, "width": 64}) for a in arrays]), device)
    vectors, scores = {}, {}
    for key, model in models.items():
        kind, seed = key.rsplit("_", 1)
        views = {view: base.normalize(value) for view, value in model.encode_chart(batch).items()}
        vectors.update({f"{key}__{view}": value for view, value in views.items()})
        music_views = {v: music[f"{key}__{v}"] for v in ("A", "S") if f"{key}__{v}" in music}
        for i in range(len(arrays)):
            for name, value in base.score_views(music_views, {v: a[i] for v, a in views.items()}).items():
                method = "fusion" if name == "fusion" else kind
                scores.setdefault((int(seed), method), []).append(value)
    del batch
    return vectors, scores


def report(summary, manifest, directory):
    condition = summary["splits"][manifest["split"]]["conditions"][CONDITION]
    lines = ["# Left-hand bias diagnostic", "", "Original-preference rates measure compatibility ordering under concentrated left-hand demand. Independent quality ratings are unavailable.", "",
             "| Method | Original preference, mean ± seed SD (%) | 95% song interval (%) |", "|---|---:|---:|"]
    for method in PROTOCOL["methods"]:
        value = condition["across_seeds"][method]["pairwise_accuracy"]
        ci = condition["song_bootstrap"]["per_method"][method]["pairwise_accuracy"]
        lines.append(f"| {method} | {100*value['mean']:.2f} ± {100*value['sample_sd']:.2f} | [{100*ci['lower_95']:.2f}, {100*ci['upper_95']:.2f}] |")
    lines += ["", "All means weight charts within audio file, audio files within song, and songs equally. Song intervals average the matched seeds before 10,000 resamples. No checkpoint is trained or selected by this diagnostic.", ""]
    for name, value in manifest["descriptors"].items():
        lines.append(f"- {name}: {value['song_macro_mean']}")
    (directory / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def evaluate(output, split, device):
    if split == "test":
        check_gate(output)
    parent = previous.verify_parent(split)
    directory = output / split
    manifest = verify_manifest(output, split)
    initial_code = code_hashes()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models, _, provenance = base.load_models(split, device)
    require(provenance == parent["checkpoint_provenance"], "Model checkpoints differ from previous benchmark")
    music, music_hashes = previous.music_embeddings(split, {e["recording_id"] for e in manifest["entries"]}, parent)
    signature = base.digest_json({"protocol": PROTOCOL, "code": initial_code, "manifest": base.sha256_file(directory / "manifest.json"),
                                  "checkpoints": provenance, "music": music_hashes, "torch": torch.__version__, "device": device})
    rows, controls = [], []
    started = time.monotonic()
    base.atomic_json(directory / "scoring_protocol.json", {"protocol": PROTOCOL, "signature": signature, "created_utc": base.now()})
    with torch.inference_mode():
        for index, item in enumerate(manifest["entries"]):
            verify_inputs(item)
            path = directory / "scored" / f"{item['chart_id']}.json"
            embedding_path = directory / "chart_embeddings" / f"{item['chart_id']}.npz"
            if path.exists():
                saved = base.read_json(path)
                require(saved["signature"] == signature, "Stale scoring cache")
                require(base.sha256_file(embedding_path) == saved["embedding_sha256"], "Chart embeddings changed")
            else:
                original = base.read_npz(item["original"])
                variant = item["variants"][0]
                arrays = [original, base.read_npz(variant["path"]), original]
                vectors, values = encode_chart_arrays(arrays, item, models, music[item["recording_id"]], device)
                base.save_npz(embedding_path, signature=np.array(signature), **vectors)
                archived = previous.archived_original_scores(split, item["chart_id"])
                errors = [abs(v[0]-v[-1]) for v in values.values()] + [abs(v[0]-archived[k]) for k,v in values.items()]
                these = [{"split": split, "seed": seed, "method": method, **{k: item[k] for k in ("chart_id", "recording_id", "family_id")},
                          "condition": CONDITION, "variant_id": CONDITION, "original_score": value[0], "shuffled_score": value[1],
                          **{k: variant["audit"][k] for k in ("actual_changed_fraction", "actual_changed_note_fraction")}}
                         for (seed, method), value in values.items()]
                saved = {"signature": signature, "rows": these, "identity_errors": errors, "embedding_sha256": base.sha256_file(embedding_path)}
                validate_scored(saved, item)
                base.atomic_json(path, saved)
            validate_scored(saved, item)
            rows.extend(saved["rows"])
            controls.extend(saved["identity_errors"])
            base.atomic_json(directory / "progress.json", {"phase": "scoring", "done": index+1, "total": len(manifest["entries"]),
                                                         "elapsed_seconds": time.monotonic()-started, "updated_utc": base.now()})
            print(f"{split} scored {index+1}/{len(manifest['entries'])}", flush=True)
    summary = summarize_perturbations(rows, bootstrap_samples=PROTOCOL["bootstrap_samples"], bootstrap_seed=PROTOCOL["bootstrap_seed"], tie_tolerance=PROTOCOL["tie_tolerance"])
    base.atomic_json(directory / "scores.json", rows)
    base.atomic_json(directory / "summary.json", summary)
    report(summary, manifest, directory)
    require(initial_code == code_hashes(), "Implementation changed during scoring")
    evaluation = {"status": "passed", "split": split, "protocol": PROTOCOL, "signature": signature,
                  "implementation_sha256": initial_code, "training_performed": False, "checkpoint_provenance": provenance,
                  "music_embedding_sha256": music_hashes, "score_rows": len(rows), "identity_max_error": max(controls),
                  "counts": manifest["counts"], "elapsed_seconds": time.monotonic()-started, "finished_utc": base.now(),
                  **{f"{name}_sha256": base.sha256_file(directory / f"{name}.json") for name in ("manifest", "scores", "summary")}}
    base.atomic_json(directory / "evaluation.json", evaluation)
    base.atomic_json(directory / "progress.json", {"phase": "complete", "status": "passed", "done": len(manifest["entries"]), "total": len(manifest["entries"])})
    print({k: evaluation[k] for k in ("status", "score_rows", "identity_max_error")}, flush=True)


def freeze(output):
    if (output / "protocol_frozen.json").exists():
        check_gate(output)
        return
    directory = output / "validation"
    evaluation = base.read_json(directory / "evaluation.json")
    require(evaluation["status"] == "passed" and evaluation["implementation_sha256"] == code_hashes(), "Validation is incomplete or stale")
    audit = base.read_json(directory / "independent_audit.json")
    require(audit["status"] == "passed", "Independent audit has not passed")
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "four_view/tests/test_hand_bias.py", "four_view/tests/test_hand_bias_benchmark.py", "tests/test_song_benchmark.py"],
                           cwd=ROOT.parent, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (output / "verification_tests.txt").write_text(tests.stdout+tests.stderr, encoding="utf-8")
    require(tests.returncode == 0, "Verification tests failed")
    fingerprints = {name: base.sha256_file(directory / name) for name in ("manifest.json", "scores.json", "summary.json", "evaluation.json", "independent_audit.json")}
    base.atomic_json(output / "protocol_frozen.json", {"protocol": PROTOCOL, "implementation_sha256": code_hashes(),
                     "validation_sha256": fingerprints, "validation_accuracy_used_as_gate": False, "frozen_utc": base.now()})
    check_gate(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate", "freeze"))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        prepare(output, args.split)
    elif args.command == "evaluate":
        evaluate(output, args.split, args.device)
    else:
        freeze(output)


if __name__ == "__main__":
    main()
