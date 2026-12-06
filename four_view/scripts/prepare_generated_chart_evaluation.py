"""Import and encode the already-selected generated charts for the fixed 77-song cohort.

Copies only final MuGDiffusion/Mapperatorinator exports and provenance. No source
files are edited, no candidates are reselected, and no event repairs are applied.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "src")]

import numpy as np

from music_chart.audio import atomic_json, sha256_file
from music_chart.osu import parse_osu, make_bars, encode_chart
from fourview.bar_shuffle import validate_notes
from fourview.render import render_chart


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def copy_verified(source, destination, expected_sha256):
    """Copy once and reject changed source or destination content on every run."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Import destination must differ from source")
    if sha256_file(source) != expected_sha256:
        raise ValueError(f"Source SHA256 differs from the audited export: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(destination) != expected_sha256:
            raise ValueError(f"Refusing to overwrite different imported content: {destination}")
    else:
        temporary = destination.with_name(destination.name + ".copying")
        if temporary.exists():
            raise ValueError(f"Incomplete prior import requires inspection: {temporary}")
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != expected_sha256:
            raise ValueError(f"Copy verification failed: {source}")
        temporary.replace(destination)
    if sha256_file(destination) != expected_sha256:
        raise ValueError(f"Imported content verification failed: {destination}")
    return {"source_path": str(source), "path": str(destination), "sha256": expected_sha256}


def save_arrays_immutable(path, arrays):
    path = Path(path).resolve()
    if path.exists():
        existing = read_npz(path)
        if set(existing) != set(arrays) or any(not np.array_equal(existing[k], arrays[k]) for k in arrays):
            raise ValueError(f"Refusing to overwrite different encoded arrays: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".npz.tmp")
        if temporary.exists():
            raise ValueError(f"Incomplete prior encoding requires inspection: {temporary}")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)
    return sha256_file(path)


def describe(arrays, star_rating, duration_seconds):
    notes = np.asarray(arrays["notes"])
    if notes.ndim != 2 or notes.shape[1] != 4 or not len(notes):
        raise ValueError("Invalid chart notes for descriptors")
    start = float(notes[:, 0].min()) / 1000
    end = float(np.where(notes[:, 3] == 1, notes[:, 1], notes[:, 0]).max()) / 1000
    span = end - start
    if span <= 0 or duration_seconds <= 0:
        raise ValueError("Chart and audio must have positive durations")
    return {
        "note_count": int(len(notes)), "hold_count": int((notes[:, 3] == 1).sum()),
        "hold_fraction": float(np.mean(notes[:, 3] == 1)),
        "note_span_seconds": span, "notes_per_second": float(len(notes) / span),
        "notes_per_audio_second": float(len(notes) / duration_seconds),
        "star_rating": float(star_rating), "first_note_seconds": start,
        "last_event_seconds": end, "audio_duration_seconds": float(duration_seconds),
        "audio_coverage_fraction": float(span / duration_seconds),
        "bars": int(len(arrays["bar_hold"])), "event_rows": int(len(arrays["event_masks"])),
    }


def encode_generated(path, expected_timing, duration_seconds):
    chart = parse_osu(path)  # requires native osu!mania and exactly four keys
    validate_notes(chart.notes)
    timing = np.asarray([[t.time_ms, t.beat_length_ms, t.meter, int(t.omit_first_barline)]
                         for t in chart.timing_points], dtype=np.float64)
    if not np.array_equal(timing, expected_timing):
        raise ValueError("Generated chart timing differs from the frozen ranked reference")
    first = min(n.start_ms for n in chart.notes)
    if first < 0 or chart.last_event_ms > duration_seconds * 1000:
        raise ValueError("Generated chart events fall outside the source recording; no repair applied")
    bars = make_bars(chart.timing_points, first, chart.last_event_ms)
    arrays = encode_chart(chart, bars, chart.timing_points)
    images, audit = render_chart(arrays)
    if images.shape != (len(bars), 3, 256, 64):
        raise ValueError("Generated visual representation has unexpected shape")
    return arrays, chart, audit


def prepare(output, inventory_path, parent_dir, source_root):
    output, inventory_path, parent_dir = [Path(p).resolve() for p in (output, inventory_path, parent_dir)]
    source_root = Path(source_root).resolve()
    if output == source_root or source_root in output.parents:
        raise ValueError("Output must not be inside the source generated collection")
    inventory = read_json(inventory_path)
    parent_path = parent_dir / "candidates.json"
    parent = read_json(parent_path)
    parent_eval = read_json(parent_dir / "evaluation.json")
    if parent["split"] != "test" or parent_eval["split"] != "test" or parent_eval["status"] != "passed":
        raise ValueError("The parent frozen test evaluation has not passed")
    if sha256_file(parent_path) != parent_eval["candidates_sha256"]:
        raise ValueError("Parent candidate manifest changed after its evaluation")
    ranked = [c for c in parent["charts"] if c["variants"]]
    targets = sorted({c["recording_id"] for c in ranked})
    if len(ranked) != 107 or len(targets) != 77 or sorted(inventory["targets"]) != targets:
        raise ValueError("Expected the exact 107-chart / 77-recording parent cohort")
    processed = ROOT.parent / "artifacts/processed"
    records = {r["recording_id"]: r for r in
               map(json.loads, (processed / "recordings.jsonl").read_text(encoding="utf-8").splitlines())}
    source_charts = {r["chart_id"]: r for r in
                     map(json.loads, (processed / "charts.jsonl").read_text(encoding="utf-8").splitlines())}
    family_by_record = {}
    entries = []
    sources = {str(inventory_path): sha256_file(inventory_path),
               str(parent_path): sha256_file(parent_path),
               str(parent_dir / "evaluation.json"): sha256_file(parent_dir / "evaluation.json")}
    for filename in ("recordings.jsonl", "charts.jsonl", "split_manifest.json"):
        sources[str(processed / filename)] = sha256_file(processed / filename)
    for item in ranked:
        rid, cid = item["recording_id"], item["chart_id"]
        record = records[rid]
        if record["split"] != "test" or record["split_group_id"] != item["family_id"]:
            raise ValueError("Ranked recording identity/family/split mismatch")
        family_by_record[rid] = item["family_id"]
        path = Path(item["original"]).resolve()
        if sha256_file(path) != item["original_sha256"]:
            raise ValueError("Parent original chart cache changed")
        arrays = read_npz(path)
        descriptors = describe(arrays, source_charts[cid]["sr"], record["duration_seconds"])
        entries.append({"chart_id": cid, "recording_id": rid, "family_id": item["family_id"],
            "source": "ranked", "array_path": str(path), "array_sha256": item["original_sha256"],
            "descriptors": descriptors, "provenance": {
                "parent_original_chart_id": cid, "parent_original_sha256": item["original_sha256"],
                "source_chart_sha256": source_charts[cid]["chart_sha256"],
                "audio_sha256": record["audio_sha256"]}})
    for generator in ("mug", "mapper"):
        group = inventory["generators"][generator]
        if not group["all_checks_passed"]:
            raise ValueError(f"Source inventory has failed checks for {generator}")
        rows = sorted(group["rows"], key=lambda r: r["recording_id"])
        if [r["recording_id"] for r in rows] != targets:
            raise ValueError("Generator must have exactly one audited final chart for each target recording")
        for row in rows:
            rid, record = row["recording_id"], records[row["recording_id"]]
            meta_path = Path(row["metadata_path"]).resolve()
            metadata = read_json(meta_path)
            if (metadata["status"] != "completed" or metadata["song_id"] != rid
                    or metadata["audio_sha256"] != record["audio_sha256"]
                    or metadata["chart_sha256"] != row["chart_sha256"]
                    or metadata["selected"]["sha256"] != row["chart_sha256"]
                    or metadata["reference_chart_sha256"] != record["reference_chart_sha256"]
                    or metadata["star_rating"] != row["star_rating"]
                    or metadata["target_sr"] != row["target_sr"]
                    or not metadata["selected"]["within_tolerance"]
                    or abs(metadata["star_rating"] - metadata["target_sr"]) > metadata["sr_tolerance"]):
                raise ValueError("Generated selection provenance changed or mismatched")
            folder = output / "imports" / generator / rid
            imported_chart = copy_verified(row["chart_path"], folder / "generated.osu", row["chart_sha256"])
            audio_name = "recording" + Path(row["audio_path"]).suffix
            imported_audio = copy_verified(row["audio_path"], folder / audio_name, record["audio_sha256"])
            imported_meta = copy_verified(meta_path, folder / "generation.json", sha256_file(meta_path))
            for value in (imported_chart, imported_audio, imported_meta):
                sources[value["source_path"]] = value["sha256"]
            reference_path = Path(source_charts[record["reference_chart_id"]]["chart_cache_path"])
            if not reference_path.is_absolute():
                reference_path = processed / reference_path
            sources[str(reference_path)] = sha256_file(reference_path)
            expected_timing = read_npz(reference_path)["timing_points"]
            arrays, chart, render_audit = encode_generated(imported_chart["path"], expected_timing, record["duration_seconds"])
            if chart.audio_filename != audio_name:
                raise ValueError("Copied chart no longer resolves to its unchanged copied audio")
            cid = f"{generator}_{rid}"
            array_path = output / "arrays" / generator / f"{rid}.npz"
            array_sha = save_arrays_immutable(array_path, arrays)
            entries.append({"chart_id": cid, "recording_id": rid, "family_id": family_by_record[rid],
                "source": generator, "array_path": str(array_path.resolve()), "array_sha256": array_sha,
                "descriptors": describe(arrays, metadata["star_rating"], record["duration_seconds"]),
                "imports": {"chart": imported_chart, "audio": imported_audio, "generation_metadata": imported_meta},
                "provenance": {"model": metadata["model"], "audio_sha256": record["audio_sha256"],
                    "reference_chart_sha256": metadata["reference_chart_sha256"],
                    "reference_grid_sha256": metadata["reference_grid_sha256"],
                    "selected_candidate_index": metadata["selected"]["candidate_index"],
                    "selected_seed": metadata["selected"]["seed"], "target_sr": metadata["target_sr"],
                    "sr_tolerance": metadata["sr_tolerance"], "within_tolerance": metadata["selected"]["within_tolerance"],
                    "selection_rule": metadata["selection_rule"], "candidate_count": len(metadata["candidates"]),
                    "timing_source": metadata["selected"]["timing_source"],
                    "normalization_policy": metadata["selected"]["normalization"]["policy"],
                    "normalization_counts": metadata["selected"]["normalization"]["counts"],
                    "no_new_repairs_or_selection": True, "reference_timing_exact_match": True,
                    "audio_bounds_valid": True, "render_audit": render_audit}})
        print(f"Imported and encoded {len(rows)} {generator} charts", flush=True)
    if len(entries) != 261 or len({c["chart_id"] for c in entries}) != 261:
        raise ValueError("Unexpected final evaluation cohort")
    entries.sort(key=lambda c: (c["recording_id"], c["source"], c["chart_id"]))
    manifest_path = output / "manifest.json"
    existing = read_json(manifest_path) if manifest_path.exists() else None
    manifest = {"schema_version": 1, "status": "prepared", "split": "test",
        "created_utc": existing["created_utc"] if existing else datetime.now(timezone.utc).isoformat(),
        "preparation_script": str(Path(__file__).resolve()), "preparation_script_sha256": sha256_file(__file__),
        "parent_test_directory": str(parent_dir), "source_inventory": str(inventory_path),
        "source_sha256": sources, "target_recording_ids": targets,
        "counts": {"ranked": 107, "mug": 77, "mapper": 77, "charts": 261,
                   "recordings": 77, "families": len(set(family_by_record.values()))},
        "parent_checkpoint_provenance": parent_eval["checkpoint_provenance"],
        "descriptor_definitions": {
            "notes_per_second": "note object count / (last hold release or tap - first onset)",
            "hold_fraction": "hold object count / total note object count",
            "audio_coverage_fraction": "note span / processed-recording container duration; not sounding-event coverage"},
        "limitations": [
            "Generated charts have no independent human quality labels; origin is not a quality label.",
            "Evaluate previously selected final exports, not raw single-sample generator outputs.",
            "Both pipelines use ranked-reference timing and target difficulty derived from retained human charts.",
            "Selection uses closest measured NoMod SR within ±0.2, with candidate-index/seed tie-breaks; no current evaluator scores.",
            "MuGDiffusion includes 90ms minijack cleanup before common normalization; both exports use logged structural normalization.",
            "Two selected generated charts fall below 3 stars within their target tolerance; retained to preserve the common cohort.",
            "Generator training-set overlap with these songs is unknown; unseen refers to the evaluator training split.",
            "Original reference cohort is the 107 charts eligible in the previous bar-shuffle test; generation SR targets may use other retained charts of the same recordings.",
        ], "entries": entries}
    if existing is not None and existing != manifest:
        raise ValueError("Existing prepared manifest differs; use a separate output directory")
    if existing is None:
        atomic_json(manifest_path, manifest)
    print(json.dumps({"manifest": str(manifest_path), "counts": manifest["counts"], "status": "prepared"}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/quality_extensions_v1/generated")
    parser.add_argument("--inventory", type=Path, default=ROOT / "artifacts/generated_evaluation_preflight/source_inventory.json")
    parser.add_argument("--parent-test", type=Path, default=ROOT / "artifacts/bar_shuffle_v1/test")
    parser.add_argument("--source-root", type=Path, required=True, help="Read-only directory containing generated exports")
    args = parser.parse_args()
    prepare(args.output, args.inventory, args.parent_test, args.source_root)


if __name__ == "__main__":
    main()
