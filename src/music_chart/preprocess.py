"""Read-only source preparation for whole-song music/chart contrastive learning."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np

from .osu import Chart, encode_chart, make_bars, note_content_hash, parse_osu

SCHEMA_VERSION = 1
DEFAULT_SEED = 20261202


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_family(artist: str, title: str) -> str:
    """Automatic, approximate song-family key; never claimed fingerprint matching."""
    def normalize(value: str, remove_cut: bool = False) -> str:
        value = unicodedata.normalize("NFKC", value).casefold()
        if remove_cut:
            qualifiers = r"(?:tv|game|short|full|radio|album|extended)\s*(?:size|ver\.?|version|edit|cut)?"
            value = re.sub(r"[\[(]\s*" + qualifiers + r"\s*[\])]", " ", value)
            value = re.sub(r"\b(?:tv|game|short|full)\s+(?:size|ver\.?|version|edit|cut)\b", " ", value)
        return " ".join("".join(c if c.isalnum() else " " for c in value).split())
    return normalize(artist) + "|" + normalize(title, True)


class DisjointSet:
    def __init__(self, values):
        self.parent = {v: v for v in values}

    def find(self, value):
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def assign_splits(recordings: dict[str, list[dict]], seed: int) -> tuple[dict, dict]:
    """Union exact recording, mapset and normalized title/artist links before split."""
    dsu = DisjointSet(recordings)
    first_seen: dict[tuple, str] = {}
    for recording_id, entries in sorted(recordings.items()):
        for entry in entries:
            meta = entry["chart"].metadata if "chart" in entry else entry["metadata"]
            keys = []
            if meta.get("beatmapset_id", -1) > 0:
                keys.append(("set", meta["beatmapset_id"]))
            for artist, title in [(meta.get("artist", ""), meta.get("title", "")),
                                  (meta.get("artist_unicode", ""), meta.get("title_unicode", ""))]:
                if artist and title:
                    keys.append(("family", normalized_family(artist, title)))
            for key in keys:
                if key in first_seen:
                    dsu.union(recording_id, first_seen[key])
                else:
                    first_seen[key] = recording_id
    components: dict[str, list[str]] = defaultdict(list)
    for rec_id in sorted(recordings):
        components[dsu.find(rec_id)].append(rec_id)
    groups = {}
    for members in components.values():
        group_id = "family_" + hashlib.sha256("\n".join(members).encode()).hexdigest()[:20]
        groups[group_id] = members
    ids = sorted(groups)
    random.Random(seed).shuffle(ids)
    n_train, n_val = int(len(ids) * .8), int(len(ids) * .1)
    assignment = {}
    group_rows = []
    for i, group_id in enumerate(ids):
        split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
        for rec_id in groups[group_id]:
            assignment[rec_id] = {"split_group_id": group_id, "split": split}
        group_rows.append({"split_group_id": group_id, "split": split, "recording_ids": groups[group_id]})
    manifest = {
        "schema_version": SCHEMA_VERSION, "seed": seed,
        "ratios": {"train": .8, "val": .1, "test": .1},
        "method": "DSU over exact audio bytes, positive mapset IDs, and normalized artist/title aliases; shuffle sorted family IDs with seeded Python Random",
        "limitations": "Automatic metadata families are approximate. No acoustic fingerprints, manual family annotation, or proof of independence across re-encodings/remixes is claimed.",
        "groups": sorted(group_rows, key=lambda x: x["split_group_id"]),
    }
    return assignment, manifest


def _find_ffprobe(explicit: str | None = None) -> str:
    candidates = [explicit, shutil.which("ffprobe"), "C:/ffmpeg/bin/ffprobe.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise RuntimeError("ffprobe not found; pass --ffprobe PATH (no packages are installed automatically)")


def audio_duration(path: Path, ffprobe: str) -> float:
    command = [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    if result.returncode:
        raise ValueError(f"ffprobe exit {result.returncode}: {result.stderr.strip()[:500]}")
    duration = float(json.loads(result.stdout)["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid ffprobe duration")
    return duration


def _json_write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _jsonl_write(path: Path, values) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def load_provenance(source: Path) -> tuple[dict, dict]:
    """Authenticate retained ranked charts using the existing collection audit."""
    folder = source.parent / "_metadata"
    audit_path = folder / "human_preprocessing_audit.json"
    verify_path = folder / "retained_source_verification.json"
    protocol_path = folder / "protocol.json"
    for path in [audit_path, verify_path, protocol_path]:
        if not path.is_file():
            raise ValueError(f"required existing ranked-source provenance missing: {path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    verify = json.loads(verify_path.read_text(encoding="utf-8-sig"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if verify.get("status") != "passed" or verify.get("issues"):
        raise ValueError("existing independent ranked-source verification did not pass")
    digest = sha256_file(audit_path)
    expected = verify.get("inputs", {}).get("human_preprocessing_audit_sha256")
    if expected != digest:
        raise ValueError("source audit hash differs from its existing independent verification")
    retained = {}
    for row in audit.get("charts", []):
        if row.get("status") == "retained" and not row.get("reasons"):
            retained[row["chart_sha256"]] = row
    provenance = {
        "protocol_id": protocol.get("protocol_id"),
        "protocol_path": str(protocol_path), "protocol_sha256": sha256_file(protocol_path),
        "audit_path": str(audit_path), "audit_sha256": digest,
        "verification_path": str(verify_path), "verification_sha256": sha256_file(verify_path),
        "verified_reference_ids_by_audio_sha256": {
            r["audio_sha256"]: r["reference_beatmap_id"] for r in verify.get("recordings", [])
        },
        "scope": "Existing ranked native 4K human charts; retained NoMod star rating strictly 3 to 4 and API chart length strictly 60 to 150 seconds; full audio retained.",
        "star_rating_calculator": "Source audit rosu-pp-py==3.1.0 NoMod; reused, not recalculated here",
        "new_human_labels": False,
    }
    return retained, provenance


def prepare(source: str | Path, output: str | Path, seed: int = DEFAULT_SEED,
            ffprobe: str | None = None, workers: int = 8) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise ValueError(f"source directory does not exist: {source}")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("output must be separate from source and its ancestors")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}; choose a new output directory to preserve atomic publication")
    retained, provenance = load_provenance(source)
    probe = _find_ffprobe(ffprobe)
    files = sorted(source.rglob("*.osu"), key=lambda p: str(p).casefold())
    excluded, warnings, entries = [], [], []
    source_digests = {}
    audio_hash_cache: dict[Path, str] = {}
    for path in files:
        try:
            file_hash = sha256_file(path)
            source_digests[path] = file_hash
            if file_hash not in retained:
                raise ValueError("chart SHA256 absent from retained ranked-source audit")
            source_row = retained[file_hash]
            chart = parse_osu(path)
            if chart.metadata["beatmap_id"] != source_row["beatmap_id"]:
                raise ValueError("chart ID differs from source audit")
            audio_path = (path.parent / chart.audio_filename.replace("\\", "/")).resolve()
            if source not in audio_path.parents:
                raise ValueError("referenced audio escapes read-only source")
            if not audio_path.is_file():
                raise ValueError(f"referenced audio missing: {audio_path}")
            if audio_path not in audio_hash_cache:
                audio_hash_cache[audio_path] = sha256_file(audio_path)
            audio_hash = audio_hash_cache[audio_path]
            if audio_hash != source_row.get("audio_sha256"):
                raise ValueError("referenced audio hash differs from ranked-source audit")
            entries.append({"chart": chart, "chart_sha256": file_hash,
                            "audio_path": audio_path, "audio_sha256": audio_hash,
                            "recording_id": "rec_" + audio_hash[:16],
                            "content_sha256": note_content_hash(chart.notes),
                            "sr": source_row.get("sr")})
        except Exception as exc:
            excluded.append({"chart_path": str(path), "stage": "parse_and_authenticate", "reason": str(exc)})
    if not entries:
        raise ValueError(f"no eligible charts; first exclusions: {excluded[:3]}")
    grouped: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        grouped[entry["recording_id"]].append(entry)
    audio_paths = sorted({e["audio_path"] for e in entries}, key=str)
    duration_cache, duration_errors = {}, {}
    def probe_one(path):
        try:
            return path, audio_duration(path, probe), None
        except Exception as exc:
            return path, None, str(exc)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for path, duration, error in pool.map(probe_one, audio_paths):
            if error:
                duration_errors[path] = error
            else:
                duration_cache[path] = duration
    duplicates, recording_data, prepared = [], [], {}
    for rec_id, variants in sorted(grouped.items()):
        variants.sort(key=lambda e: (e["chart"].metadata["beatmap_id"], str(e["chart"].path)))
        reference = variants[0]
        expected_ref = provenance["verified_reference_ids_by_audio_sha256"].get(reference["audio_sha256"])
        if expected_ref != reference["chart"].metadata["beatmap_id"]:
            for e in variants:
                excluded.append({"chart_path": str(e["chart"].path), "stage": "reference", "reason": "lowest parseable reference differs from frozen ranked-source reference"})
            continue
        usable_paths = sorted({e["audio_path"] for e in variants if e["audio_path"] in duration_cache}, key=str)
        if not usable_paths:
            for e in variants:
                excluded.append({"chart_path": str(e["chart"].path), "stage": "audio", "reason": duration_errors.get(e["audio_path"], "audio duration unavailable")})
            continue
        audio_path = usable_paths[0]
        duration = duration_cache[audio_path]
        unique, seen_content = [], {}
        for entry in variants:
            content = entry["content_sha256"]
            if content in seen_content:
                duplicates.append({"chart_path": str(entry["chart"].path), "retained_chart_path": str(seen_content[content]["chart"].path), "recording_id": rec_id, "reason": "identical canonical lane/type/start/end gameplay within exact recording; SV is outside this experiment"})
            else:
                seen_content[content] = entry
                unique.append(entry)
        first = min(e["chart"].notes[0].start_ms for e in unique)
        last = max(e["chart"].last_event_ms for e in unique)
        timing = reference["chart"].timing_points
        try:
            bars = make_bars(timing, first, last)
        except Exception as exc:
            for e in unique:
                excluded.append({"chart_path": str(e["chart"].path), "stage": "shared_grid", "reason": str(exc)})
            continue
        valid = []
        for e in unique:
            chart = e["chart"]
            try:
                arrays = encode_chart(chart, bars, timing)
                chart_id = "chart_" + hashlib.sha256((rec_id + e["content_sha256"]).encode()).hexdigest()[:24]
                e.update(chart_id=chart_id, arrays=arrays, audio_path=audio_path)
                valid.append(e)
                if chart.timing_points != timing:
                    warnings.append({"chart_id": chart_id, "kind": "variant_timing_differs", "action": "used frozen reference grid, preserved original event times"})
                if chart.notes[0].start_ms < timing[0].time_ms:
                    warnings.append({"chart_id": chart_id, "kind": "events_before_first_redline", "action": "extrapolated first ranked section backward; did not estimate timing"})
                if chart.last_event_ms > duration * 1000:
                    warnings.append({"chart_id": chart_id, "kind": "event_after_audio_duration", "last_event_ms": chart.last_event_ms, "audio_duration_seconds": duration, "action": "preserved event; no clipping"})
            except Exception as exc:
                excluded.append({"chart_path": str(chart.path), "stage": "encode", "reason": str(exc)})
        if valid:
            reference_matches = [e for e in valid if e["chart"].metadata["beatmap_id"] == expected_ref]
            if not reference_matches:
                for e in valid:
                    excluded.append({"chart_path": str(e["chart"].path), "stage": "reference", "reason": "frozen ranked reference failed feature encoding"})
                continue
            prepared[rec_id] = valid
            reference_id = reference_matches[0]["chart_id"]
            recording_data.append({"recording_id": rec_id, "audio_path": str(audio_path),
                                   "audio_sha256": reference["audio_sha256"], "duration_seconds": duration,
                                   "duration_method": "ffprobe format.duration (container duration, not decoded sample count)",
                                   "chart_ids": [e["chart_id"] for e in valid], "reference_chart_id": reference_id,
                                   "reference_beatmap_id": expected_ref,
                                   "reference_chart_sha256": reference["chart_sha256"]})
    if not prepared:
        raise ValueError("no recordings survived preparation")
    assignment, split_manifest = assign_splits(prepared, seed)
    charts = []
    bar_counts, event_counts, note_counts = [], [], []
    partial_count = 0
    for rec_id, variants in sorted(prepared.items()):
        for e in variants:
            chart, arrays = e["chart"], e["arrays"]
            charts.append({"chart_id": e["chart_id"], "recording_id": rec_id, **assignment[rec_id],
                           "chart_cache_path": str(output / "charts" / (e["chart_id"] + ".npz")),
                           "chart_path": str(chart.path), "audio_path": str(e["audio_path"]),
                           "metadata": chart.metadata, "sr": e["sr"], "chart_sha256": e["chart_sha256"],
                           "content_sha256": e["content_sha256"], "n_bars": len(arrays["bar_features"]),
                           "n_events": len(arrays["event_masks"]), "n_notes": len(chart.notes)})
            bar_counts.append(len(arrays["bar_features"]))
            event_counts.append(len(arrays["event_masks"]))
            note_counts.append(len(chart.notes))
            partial_count += int(arrays["bar_features"][:, 4].sum())
    for rec in recording_data:
        rec.update(assignment[rec["recording_id"]])
    charts.sort(key=lambda x: x["chart_id"])
    recording_data.sort(key=lambda x: x["recording_id"])
    split_counts = {split: {"families": sum(g["split"] == split for g in split_manifest["groups"]),
                            "recordings": sum(r["split"] == split for r in recording_data),
                            "charts": sum(c["split"] == split for c in charts)} for split in ["train", "val", "test"]}
    def stats(values):
        return {"min": min(values), "max": max(values), "mean": float(np.mean(values))}
    # Re-read integrity, not musical timing verification. Source is never opened for writing.
    changed = [str(path) for path, digest in source_digests.items() if sha256_file(path) != digest]
    changed_audio = [str(path) for path, digest in audio_hash_cache.items() if sha256_file(path) != digest]
    if changed or changed_audio:
        raise RuntimeError(f"source changed during processing: {(changed + changed_audio)[:5]}")
    audit = {
        "schema_version": SCHEMA_VERSION, "status": "complete", "source": str(source), "output": str(output), "seed": seed,
        "source_provenance": provenance,
        "counts": {"source_osu_files": len(files), "authenticated_parseable_charts": len(entries),
                   "referenced_audio_paths": len(audio_hash_cache), "recordings": len(recording_data),
                   "retained_charts": len(charts), "deduplicated_charts": len(duplicates),
                   "excluded_charts": len(excluded), "song_families": len(split_manifest["groups"]),
                   "bar_fragments": sum(bar_counts), "partial_bar_fragments": partial_count,
                   "event_rows": sum(event_counts), "raw_notes": sum(note_counts)},
        "split_counts": split_counts,
        "chart_statistics": {"bars": stats(bar_counts), "event_rows": stats(event_counts), "notes": stats(note_counts)},
        "timing_policy": "Frozen lowest retained ranked BeatmapID per exact audio recording; original note/release milliseconds preserved; inherited SV never changes beat grid; red resets produce partial fragments; omit-first display flag retained; first timing section extrapolated backward if needed.",
        "extent_policy": "Each chart covers its first occupied through final-event bar, including internal empty bars and a final release at a boundary. No chart feature receives exact audio duration or reference identity.",
        "source_integrity": {"chart_sha256_rechecked": len(source_digests), "audio_sha256_rechecked": len(audio_hash_cache), "changed_files": [], "source_writes": False},
        "recording_identity": "SHA256 of exact audio bytes only; re-encodings are not asserted equivalent positive pairs",
        "split_limitations": split_manifest["limitations"],
        "reference_identity_is_metadata_only": True,
        "feature_schema": {"event_masks": ["tap_mask", "hold_start_mask", "hold_end_mask"],
                           "event_features": ["phase_in_bar", "beat_offset", "seconds_offset", "delta_seconds", "delta_beats", "log1p_delta_ms"],
                           "bar_features": ["meter_div4", "log_beat_length_div500", "duration_seconds", "actual_beats_div4", "partial", "omit_first_barline", "normalized_progress", "relative_start_seconds_div60"],
                           "bar_hold": ["carry_in_before_boundary_events", "carry_out_before_next_boundary_events"]},
        "excluded": excluded, "duplicates": duplicates, "warnings": warnings,
        "warning_counts": dict(Counter(w["kind"] for w in warnings)),
        "audio_probe_errors": [{"audio_path": str(p), "reason": e} for p, e in duration_errors.items()],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    try:
        (staging / "charts").mkdir()
        for variants in prepared.values():
            for e in variants:
                np.savez_compressed(staging / "charts" / (e["chart_id"] + ".npz"), **e["arrays"])
        _jsonl_write(staging / "charts.jsonl", charts)
        _jsonl_write(staging / "recordings.jsonl", recording_data)
        _json_write(staging / "split_manifest.json", split_manifest)
        _json_write(staging / "audit.json", audit)
        os.replace(staging, output)
    except Exception:
        # Only this invocation's known temporary directory is removed.
        if staging.parent == output.parent and staging.name.startswith(output.name + ".building-"):
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Existing ranked cleaned source, read only")
    parser.add_argument("--output", required=True, help="New separate processed output directory")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--ffprobe")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        audit = prepare(args.source, args.output, args.seed, args.ffprobe, args.workers)
    except Exception as exc:
        print(f"preprocessing failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"counts": audit["counts"], "split_counts": audit["split_counts"], "output": audit["output"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
