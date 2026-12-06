"""Separate frozen-model experiments for lane diagnostics and generated charts.

Does not edit the completed bar_shuffle_v1 protocol, data, results or checkpoints.
Generated sources and lane-only changes are NOT labelled low-quality examples.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import run_bar_shuffle_benchmark as base

import numpy as np
import torch

from fourview.bar_shuffle import prepare_chart
from fourview.lane_perturbation import transform_chart
from fourview.generated_metrics import summarize_generated, write_generated_report, plot_generated_summary
from fourview.shuffle_metrics import summarize_rows

ROOT = base.ROOT
PARENT = ROOT / "artifacts/bar_shuffle_v1"
DEFAULT_OUTPUT = ROOT / "artifacts/quality_extensions_v1"
MODES = ("global_mirror", "bar_mirror", "bar_permutation", "temporal_plus_bar_permutation")
PROTOCOL = {
    "version": "quality_extensions_v1", "seed": 20261206,
    "model_seeds": list(base.SEEDS), "methods": ["two_view", "four_view", "fusion"],
    "lane_modes": list(MODES), "local_variants": 10, "duplicate_retry_limit": 32,
    "bar_mirror": "independent Bernoulli(0.5) reversal on each v1-eligible bar",
    "bar_permutation": "independent uniform nonidentity 4-lane bijection on each v1-eligible bar",
    "combined": "apply bar_permutation to each saved 100%-eligible temporal candidate",
    "global_mirror": "one whole-chart lane->3-lane control, including crossing holds",
    "lane_labels": "diagnostic transformations; no automatic quality-negative labels",
    "generated_labels": "ranked/mug/mapper source labels, not positive/negative quality labels",
    "precision": "fp32", "tf32": False, "chart_batch_size": 8,
    "tie_tolerance": 1e-6, "identity_tolerance": 1e-5,
    "bootstrap_samples": 10000, "bootstrap_seed": 20261206,
    "generated_cohort": "77 recording IDs with evaluable original charts in existing test benchmark",
    "human_reference": "all 107 previously eligible originals; equal-chart average within recording",
    "test_status": "Exploratory extension specified after observing v1 test results; not a fresh confirmatory test",
}


def code_hashes():
    paths = [Path(__file__), ROOT / "fourview/lane_perturbation.py", ROOT / "fourview/generated_metrics.py",
             ROOT / "scripts/prepare_generated_chart_evaluation.py"]
    return {**base.implementation_hashes(), **{str(p.resolve()): base.sha256_file(p) for p in paths}}


def verify_parent(split):
    base.check_test_gate(PARENT)
    report = base.read_json(PARENT / split / "evaluation.json")
    if report["status"] != "passed" or report["implementation_sha256"] != base.implementation_hashes():
        raise ValueError("Parent evaluation is not intact")
    for name in ("candidates", "scores", "summary"):
        if base.sha256_file(PARENT / split / f"{name}.json") != report[f"{name}_sha256"]:
            raise ValueError("Parent evaluation artifact changed")
    return report


def seeded(*values):
    return int.from_bytes(hashlib.sha256(":".join(map(str, (PROTOCOL["seed"], *values))).encode()).digest()[:8], "little")


def lane_gate(output):
    gate = base.read_json(output / "lanes/protocol_frozen.json")
    if gate["protocol"] != PROTOCOL or gate["implementation_sha256"] != code_hashes():
        raise ValueError("Lane protocol/code changed after validation")
    path = output / "lanes/validation/evaluation.json"
    if base.sha256_file(path) != gate["validation_sha256"]:
        raise ValueError("Lane validation report changed")
    report = base.read_json(path)
    if report["status"] != "passed" or report["protocol"] != PROTOCOL or report["implementation_sha256"] != code_hashes():
        raise ValueError("Lane validation status/protocol changed")
    for name in ("scores", "summary", "manifest"):
        if base.sha256_file(path.parent / f"{name}.json") != report[f"{name}_sha256"]:
            raise ValueError("Lane validation scores changed")


def prepare_lanes(output, split):
    if split == "test":
        lane_gate(output)
    parent = verify_parent(split)
    source = base.read_json(PARENT / split / "candidates.json")
    directory = output / "lanes" / split
    if (directory / "manifest.json").exists():
        existing = base.read_json(directory / "manifest.json")
        if existing["protocol"] != PROTOCOL or existing["implementation_sha256"] != code_hashes():
            raise ValueError("Existing lane preparation is stale; use a new output directory")
        for item in existing["entries"]:
            verify_entry_inputs(item, "lanes")
        print(f"Verified existing {split} lane candidates", flush=True)
        return
    manifest = {"protocol": PROTOCOL, "split": split, "created_utc": base.now(),
        "parent_candidates_sha256": parent["candidates_sha256"], "implementation_sha256": code_hashes(), "entries": []}
    items = [c for c in source["charts"] if c["variants"]]
    for index, item in enumerate(items):
        arrays = base.read_npz(item["original"])
        if base.sha256_file(item["original"]) != item["original_sha256"]:
            raise ValueError("Parent original changed")
        context = prepare_chart(arrays)
        entry = {k: item[k] for k in ("chart_id", "recording_id", "family_id", "original", "original_sha256")}
        entry.update(variants=[], skipped=[])
        for mode in MODES:
            temporal = [v for v in item["variants"] if v["condition"] == "100"]
            repetitions = 1 if mode == "global_mirror" else (len(temporal) if mode.startswith("temporal") else 10)
            seen = set()
            for repetition in range(repetitions):
                source_context = context
                if mode.startswith("temporal"):
                    temporal_variant = temporal[repetition]
                    if base.sha256_file(temporal_variant["path"]) != temporal_variant["sha256"]:
                        raise ValueError("Parent temporal candidate changed")
                    source_context = prepare_chart(base.read_npz(temporal_variant["path"]))
                accepted = False
                for retry in range(PROTOCOL["duplicate_retry_limit"]):
                    seed = seeded(split, item["chart_id"], mode, repetition, retry)
                    candidate, audit = transform_chart(source_context, "bar_permutation" if mode.startswith("temporal") else mode, seed)
                    if candidate is None:
                        if mode == "global_mirror":
                            candidate = arrays
                            audit = {**audit, "retained_identity_control": True}
                        else:
                            continue
                    content = base.canonical_note_key(candidate["notes"])
                    if content not in seen and (mode == "global_mirror" or content != base.canonical_note_key(arrays["notes"])):
                        accepted = True
                        break
                if not accepted:
                    entry["skipped"].append({"mode": mode, "repetition": repetition, "audit": audit})
                    continue
                seen.add(content)
                vid = f"{mode}_{repetition:02d}"
                path = directory / "charts" / item["chart_id"] / f"{vid}.npz"
                base.render_chart(candidate)
                base.save_npz(path, **candidate)
                entry["variants"].append({"variant_id": vid, "condition": mode, "path": str(path.resolve()),
                    "sha256": base.sha256_file(path), "seed": seed, "audit": audit,
                    "temporal_parent": temporal[repetition]["variant_id"] if mode.startswith("temporal") else None})
        manifest["entries"].append(entry)
        base.atomic_json(directory / "progress.json", {"phase": "prepare", "done": index+1, "total": len(items), "updated_utc": base.now()})
        print(f"{split} lanes prepared {index+1}/{len(items)}: {len(entry['variants'])}", flush=True)
    manifest["counts"] = {"charts": len(items), "recordings": len({x['recording_id'] for x in items}),
        "families": len({x['family_id'] for x in items}),
        "variants_by_condition": dict(Counter(v["condition"] for e in manifest["entries"] for v in e["variants"]))}
    base.atomic_json(directory / "manifest.json", manifest)
    print(json.dumps(manifest["counts"]), flush=True)


def music_embeddings(split, rids, parent):
    result, hashes = {}, {}
    for rid in sorted(rids):
        path = PARENT / split / "music_embeddings" / f"{rid}.npz"
        values = base.read_npz(path)
        if str(values.pop("signature").item()) != parent["signature"]:
            raise ValueError("Parent music embedding signature mismatch")
        expected = {f"{kind}_{seed}__{view}" for seed in base.SEEDS for kind in ("two_view", "four_view")
                    for view in (("A",) if kind == "two_view" else ("A", "S"))}
        if set(values) != expected or any(v.shape != (256,) or not np.isfinite(v).all()
                or not np.isclose(np.linalg.norm(v), 1, atol=5e-6, rtol=0) for v in values.values()):
            raise ValueError("Invalid parent music embeddings")
        result[rid], hashes[str(path.resolve())] = values, base.sha256_file(path)
    return result, hashes


def score_arrays(arrays, item, models, music, device):
    result = {key: {} for key in models}
    for start in range(0, len(arrays), PROTOCOL["chart_batch_size"]):
        samples = [base.chart_sample(a, item, {"height": 256, "width": 64}) for a in arrays[start:start+PROTOCOL["chart_batch_size"]]]
        batch = base.move_batch(base.collate_fourview(samples), device)
        for key, model in models.items():
            for view, values in model.encode_chart(batch).items():
                result[key].setdefault(view, []).append(base.normalize(values))
        del batch, samples
    scores = {}
    for key, views in result.items():
        kind, seed = key.rsplit("_", 1)
        vectors = {v: np.concatenate(parts) for v, parts in views.items()}
        song = {v: music[f"{key}__{v}"] for v in ("A", "S") if f"{key}__{v}" in music}
        for i in range(len(arrays)):
            for name, value in base.score_views(song, {v: a[i] for v, a in vectors.items()}).items():
                method = "fusion" if name == "fusion" else kind
                scores.setdefault((int(seed), method), []).append(value)
    return scores


def archived_original_scores(split, cid):
    data = base.read_json(PARENT / split / "chart_scores" / f"{cid}.json")
    return {(r["seed"], r["method"]): r["original_score"] for r in data["rows"]}


def verify_entry_inputs(item, track):
    if track == "generated":
        pairs = [(item["array_path"], item["array_sha256"])]
        pairs += [(v["path"], v["sha256"]) for v in item.get("imports", {}).values()]
    else:
        pairs = [(item["original"], item["original_sha256"])] + [(v["path"], v["sha256"]) for v in item["variants"]]
    for path, expected in pairs:
        if base.sha256_file(path) != expected:
            raise ValueError(f"Extension input changed: {path}")


def verify_scored_entry(saved, item, track):
    system_keys = {(s,m) for s in base.SEEDS for m in PROTOCOL["methods"]}
    expected = system_keys if track == "generated" else {
        (s,m,v["condition"],v["variant_id"]) for s,m in system_keys for v in item["variants"]}
    keys = []
    for row in saved["rows"]:
        if any(row[k] != item[k] for k in ("recording_id", "family_id", "chart_id")):
            raise ValueError("Cached row identity differs from manifest")
        if track == "generated":
            if row["source"] != item["source"]:
                raise ValueError("Cached source differs from manifest")
            keys.append((row["seed"],row["method"]))
            values = [row["score"]]
        else:
            keys.append((row["seed"],row["method"],row["condition"],row["variant_id"]))
            values = [row["original_score"],row["shuffled_score"]]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite cached score")
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incomplete or mismatched extension score cache")
    count = 18 if track == "lanes" or item.get("source") == "ranked" else 9
    errors = saved["identity_errors"]
    if len(errors) != count or any(not np.isfinite(v) or not 0 <= v <= PROTOCOL["identity_tolerance"] for v in errors):
        raise ValueError("Missing or failed identity controls")


def score(output, track, split, device):
    if track == "lanes" and split == "test":
        lane_gate(output)
    parent = verify_parent(split)
    directory = output / track / split if track == "lanes" else output / "generated"
    manifest = base.read_json(directory / "manifest.json")
    if track == "lanes" and (manifest["protocol"] != PROTOCOL or manifest["implementation_sha256"] != code_hashes()):
        raise ValueError("Lane candidate protocol/code mismatch")
    if track == "generated":
        if manifest["status"] != "prepared" or manifest["split"] != "test":
            raise ValueError("Generated preparation is incomplete or has wrong split")
        if manifest["preparation_script_sha256"] != base.sha256_file(ROOT / "scripts/prepare_generated_chart_evaluation.py"):
            raise ValueError("Generated preparation implementation changed")
        if manifest["parent_checkpoint_provenance"] != parent["checkpoint_provenance"]:
            raise ValueError("Generated cohort references different checkpoints")
        for path, expected in manifest["source_sha256"].items():
            if base.sha256_file(path) != expected:
                raise ValueError(f"Generation preparation source changed: {path}")
        parent_items = [c for c in base.read_json(PARENT / "test/candidates.json")["charts"] if c["variants"]]
        target_ids = sorted({c["recording_id"] for c in parent_items})
        if manifest["target_recording_ids"] != target_ids or len(target_ids) != 77:
            raise ValueError("Generated target recording cohort changed")
        if Counter(e["source"] for e in manifest["entries"]) != {"ranked":107,"mug":77,"mapper":77}:
            raise ValueError("Generated/reference source counts changed")
        expected_ranked = {(e["chart_id"],e["recording_id"],e["family_id"]) for e in parent_items}
        actual_ranked = {(e["chart_id"],e["recording_id"],e["family_id"]) for e in manifest["entries"] if e["source"] == "ranked"}
        if actual_ranked != expected_ranked:
            raise ValueError("Ranked reference cohort changed")
        family_map = {e["recording_id"]:e["family_id"] for e in parent_items}
        for source in ("mug","mapper"):
            entries_for_source = [e for e in manifest["entries"] if e["source"] == source]
            if sorted(e["recording_id"] for e in entries_for_source) != target_ids or any(e["family_id"] != family_map[e["recording_id"]] for e in entries_for_source):
                raise ValueError("Generated recording/family coverage changed")
    initial_code = code_hashes()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models, _, provenance = base.load_models(split, device)
    if provenance != parent["checkpoint_provenance"]:
        raise ValueError("Models differ from the parent benchmark")
    entries = manifest["entries"]
    rids = {x["recording_id"] for x in entries}
    music, music_hashes = music_embeddings(split, rids, parent)
    signature = base.digest_json({"protocol": PROTOCOL, "code": initial_code, "manifest": base.sha256_file(directory / "manifest.json"),
        "checkpoints": provenance, "music": music_hashes, "torch": torch.__version__, "device": device,
        "parent_evaluation": base.sha256_file(PARENT / split / "evaluation.json")})
    protocol_path = directory / "scoring_protocol.json"
    if protocol_path.exists() and base.read_json(protocol_path)["signature"] != signature:
        raise ValueError("Existing scoring protocol differs; use a separate output directory")
    base.atomic_json(directory / "scoring_protocol.json", {"protocol": PROTOCOL, "signature": signature,
        "implementation_sha256": initial_code, "created_utc": base.now()})
    rows, identity_errors = [], []
    start_time = time.monotonic()
    with torch.inference_mode():
        for index, item in enumerate(entries):
            verify_entry_inputs(item, track)
            path = directory / "scored" / f"{item['chart_id']}.json"
            if path.exists():
                saved = base.read_json(path)
                if saved["signature"] != signature:
                    raise ValueError("Stale extension score cache")
            else:
                if track == "generated":
                    if base.sha256_file(item["array_path"]) != item["array_sha256"]:
                        raise ValueError("Generated/reference input changed")
                    arrays = base.read_npz(item["array_path"])
                    values = score_arrays([arrays, arrays], item, models, music[item["recording_id"]], device)
                    these = [{"seed": seed, "method": method, "recording_id": item["recording_id"],
                        "family_id": item["family_id"], "chart_id": item["chart_id"], "source": item["source"],
                        "score": v[0], **item["descriptors"]} for (seed, method), v in values.items()]
                    errors = [abs(v[0]-v[-1]) for v in values.values()]
                    if item["source"] == "ranked":
                        previous = archived_original_scores(split, item["chart_id"])
                        errors.extend(abs(v[0]-previous[k]) for k,v in values.items())
                else:
                    if base.sha256_file(item["original"]) != item["original_sha256"]:
                        raise ValueError("Lane original changed")
                    original = base.read_npz(item["original"])
                    arrays = [original]
                    for variant in item["variants"]:
                        if base.sha256_file(variant["path"]) != variant["sha256"]:
                            raise ValueError("Lane candidate changed")
                        arrays.append(base.read_npz(variant["path"]))
                    values = score_arrays(arrays+[original], item, models, music[item["recording_id"]], device)
                    these = [{"split": split, "seed": seed, "method": method, "recording_id": item["recording_id"],
                        "family_id": item["family_id"], "chart_id": item["chart_id"], "condition": variant["condition"],
                        "variant_id": variant["variant_id"], "original_score": values_for_method[0],
                        "shuffled_score": values_for_method[j+1]} for (seed, method), values_for_method in values.items()
                        for j, variant in enumerate(item["variants"])]
                    previous = archived_original_scores(split, item["chart_id"])
                    errors = [abs(v[0]-v[-1]) for v in values.values()] + [abs(v[0]-previous[k]) for k,v in values.items()]
                saved = {"signature": signature, "rows": these, "identity_errors": errors}
                base.atomic_json(path, saved)
            verify_scored_entry(saved, item, track)
            rows.extend(saved["rows"])
            identity_errors.extend(saved["identity_errors"])
            base.atomic_json(directory / "progress.json", {"phase": "scoring", "done": index+1,
                "total": len(entries), "elapsed_seconds": time.monotonic()-start_time, "updated_utc": base.now()})
            print(f"{track}/{split} scored {index+1}/{len(entries)}", flush=True)
    if track == "generated":
        summary = summarize_generated(rows, bootstrap_samples=10000, seed=20261206, tie_tol=1e-6)
        write_generated_report(summary, directory / "results.md")
        plot_generated_summary(summary, directory / "results")
    else:
        summary = summarize_rows(rows, bootstrap_samples=10000, bootstrap_seed=20261206, tie_tolerance=1e-6)
        lane_report(summary, rows, directory)
    base.atomic_json(directory / "scores.json", rows)
    base.atomic_json(directory / "summary.json", summary)
    if initial_code != code_hashes():
        raise ValueError("Extension implementation changed while scoring")
    report = {"status": "passed", "track": track, "split": split, "protocol": PROTOCOL,
        "implementation_sha256": initial_code, "signature": signature, "training_performed": False,
        "checkpoint_provenance": provenance, "parent_evaluation_sha256": base.sha256_file(PARENT / split / "evaluation.json"),
        "manifest_sha256": base.sha256_file(directory / "manifest.json"), "music_embedding_sha256": music_hashes,
        "score_rows": len(rows), "identity_max_error": max(identity_errors), "finished_utc": base.now(),
        "scores_sha256": base.sha256_file(directory / "scores.json"), "summary_sha256": base.sha256_file(directory / "summary.json")}
    base.atomic_json(directory / "evaluation.json", report)
    base.atomic_json(directory / "progress.json", {"phase": "complete", "status": "passed", "done": len(entries), "total": len(entries)})
    print(json.dumps({k: report[k] for k in ("status", "track", "split", "score_rows", "identity_max_error")}), flush=True)


def lane_report(summary, rows, directory):
    lines = ["# Lane and combined-transformation diagnostics", "",
        "These are original-preference rates, not chart-quality accuracy. Whole-chart mirroring preserves musical timing; "
        "bar-wise bijections also preserve onset/release times and chord sizes. Sensitivity alone is not evidence of better alignment assessment.", "",
        "Values: mean ± sample SD across three training seeds, percentage points. Variants are averaged within chart, then recording.", "",
        "| Condition | Two-view | Four-view direct | Fusion |", "|---|---:|---:|---:|"]
    conditions = next(iter(summary["splits"].values()))["conditions"]
    for mode in MODES:
        if mode not in conditions:
            continue
        cells = []
        for method in PROTOCOL["methods"]:
            v = conditions[mode]["across_seeds"][method]["pairwise_accuracy"]
            cells.append(f"{100*v['mean']:.2f} ± {100*v['sample_sd']:.2f}")
        lines.append("| " + " | ".join([mode, *cells]) + " |")
    lines += ["", "The combined condition starts from each existing 100%-eligible temporal shuffle and applies a bar-wise lane permutation. "
        "Whole-chart mirror has one control per original; local conditions have up to ten unique changed candidates.", "",
        "The test extension is exploratory: v1 test outcomes were already observed. No model fitting or condition selection by these new scores occurs."]
    (directory / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(MODES))
    for offset, method in zip((-.18, 0, .18), PROTOCOL["methods"]):
        y = [100*conditions[c]["across_seeds"][method]["pairwise_accuracy"]["mean"] for c in MODES]
        ax.plot(x+offset, y, "o", label=method.replace("_", " "))
    ax.axhline(50, color=".6", linestyle="--")
    ax.set(xticks=x, xticklabels=["Whole-chart\nmirror", "Bar-wise\nmirror", "Bar-wise\npermutation", "Temporal +\nlane permutation"],
           ylabel="Original-preference rate (%)", ylim=(0,100), title=f"Lane diagnostics: {next(iter(summary['splits']))}")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.text(.5, .01, "Mean across three seeds; diagnostic preferences, not human-validated quality accuracy.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(directory / "results.png", dpi=180)
    plt.close(fig)


def freeze_lanes(output):
    if (output / "lanes/protocol_frozen.json").exists():
        lane_gate(output)
        return
    report_path = output / "lanes/validation/evaluation.json"
    report = base.read_json(report_path)
    if report["status"] != "passed" or report["implementation_sha256"] != code_hashes():
        raise ValueError("Lane validation is incomplete or stale")
    test_tmp = output / "test_tmp" / f"run_{time.time_ns()}"
    test_tmp.parent.mkdir(parents=True, exist_ok=True)
    tests = ["four_view/tests/test_lane_perturbation.py", "four_view/tests/test_generated_metrics.py",
             "four_view/tests/test_prepare_generated_chart_evaluation.py", "four_view/tests/test_quality_extensions.py"]
    check = subprocess.run([sys.executable,"-m","pytest","-q","--basetemp",str(test_tmp),*tests],
        cwd=ROOT.parent, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (output / "verification_tests.txt").write_text(check.stdout+check.stderr, encoding="utf-8")
    print(check.stdout+check.stderr, flush=True)
    if check.returncode:
        raise ValueError("Extension verification tests failed")
    base.atomic_json(output / "lanes/protocol_frozen.json", {"protocol": PROTOCOL,
        "implementation_sha256": code_hashes(), "validation_sha256": base.sha256_file(report_path),
        "frozen_utc": base.now(), "validation_accuracy_used_as_gate": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare-lanes","score-lanes","score-generated","freeze-lanes"])
    parser.add_argument("--split", choices=["validation","test"], default="validation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare-lanes":
        prepare_lanes(output, args.split)
    elif args.command == "score-lanes":
        score(output, "lanes", args.split, args.device)
    elif args.command == "score-generated":
        score(output, "generated", "test", args.device)
    else:
        freeze_lanes(output)


if __name__ == "__main__":
    main()
