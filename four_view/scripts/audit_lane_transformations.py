"""Independent NPZ audit of lane transformations and their temporal parents.

Does not import the production lane/bar transformation or scoring code.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODES = ("global_mirror", "bar_mirror", "bar_permutation", "temporal_plus_bar_permutation")
IDENTITY = (0, 1, 2, 3)
MIRROR = (3, 2, 1, 0)
PERMUTATIONS = tuple(p for p in permutations(range(4)) if p != IDENTITY)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(path, expected_hash):
    require(sha256(path) == expected_hash, f"File hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


def note_counter(notes, lane=True, rounded=False):
    values = np.asarray(notes)
    if rounded:
        values = np.round(values, 6)
    columns = (0, 1, 2, 3) if lane else (0, 1, 3)
    return Counter(tuple(row[k] for k in columns) for row in values)


def canonical_key(notes):
    return tuple(sorted(note_counter(notes, rounded=True).items()))


def validate_arrays(arrays):
    notes = arrays["notes"]
    require(notes.ndim == 2 and notes.shape[1] == 4 and len(notes), "Malformed notes")
    require(np.isfinite(notes).all(), "Nonfinite note")
    require(np.all(notes[:, 2:] == np.round(notes[:, 2:])), "Nonintegral note type or lane")
    require(np.all((0 <= notes[:, 2]) & (notes[:, 2] < 4)), "Invalid lane")
    require(np.all((notes[:, 3] == 0) | (notes[:, 3] == 1)), "Invalid note type")
    require(np.all(np.diff(notes[:, 0]) >= 0), "Notes not chronological")
    prior_start, prior_end = [-np.inf]*4, [-np.inf]*4
    events = {}
    for start, end, lane_value, kind_value in notes:
        lane, kind = int(lane_value), int(kind_value)
        require(start != prior_start[lane] and start >= prior_end[lane], "Lane occupancy conflict")
        require((end > start) if kind else (end == -1), "Invalid hold duration/tap sentinel")
        prior_start[lane], prior_end[lane] = start, end if kind else start
        events.setdefault(start, [0, 0, 0])[kind] |= 1 << lane
        if kind:
            events.setdefault(end, [0, 0, 0])[2] |= 1 << lane
    times = np.asarray(sorted(events), dtype=np.float64)
    masks = np.asarray([events[t] for t in times], dtype=np.int64)
    require(np.array_equal(times, arrays["event_time_ms"]), "Raw-note/event-time disagreement")
    require(np.array_equal(masks, arrays["event_masks"]), "Raw-note/event-mask disagreement")
    bounds = arrays["bar_bounds_ms"]
    require(bounds.ndim == 2 and bounds.shape[1] == 2 and len(bounds), "Invalid bar bounds")
    require(np.all(bounds[:, 0] < bounds[:, 1]), "Empty/inverted bar")
    require(np.array_equal(bounds[:-1, 1], bounds[1:, 0]), "Noncontiguous bar bounds")
    boundaries = np.r_[bounds[:, 0], bounds[-1, 1]]
    require(np.array_equal(np.searchsorted(times, boundaries, side="left"), arrays["bar_offsets"]), "Bad bar offsets")
    carry = np.zeros(len(boundaries), dtype=np.int64)
    for start, end, lane, kind in notes:
        if kind:
            carry[(start < boundaries) & (boundaries <= end)] |= 1 << int(lane)
    require(np.array_equal(np.column_stack((carry[:-1], carry[1:])), arrays["bar_hold"]), "Raw-note/carry disagreement")


def safe_indices(arrays):
    """Derive the v1 mask from bounds/timing/carry, without importing v1."""
    bounds, timing = arrays["bar_bounds_ms"], arrays["timing_points"]
    grouped = defaultdict(list)
    resets = timing[1:, 0]
    for i, (start, end) in enumerate(bounds):
        if i in (0, len(bounds)-1) or arrays["bar_features"][i, 4] != 0:
            continue
        if (np.any(np.isclose(resets, start, atol=1e-7, rtol=0))
                or np.any(np.isclose(resets, end, atol=1e-7, rtol=0))):
            continue
        if np.any(arrays["bar_hold"][i]):
            continue
        section = max(0, int(np.searchsorted(timing[:, 0], start, side="right")-1))
        key = (section, int(timing[section, 2]), round(float(timing[section, 1]), 6), round(float(end-start), 6))
        grouped[key].append(i)
    return sorted(index for group in grouped.values() if len(group) >= 2 for index in group)


def changed_bar_indices(before, after):
    changed = []
    for index in range(len(before["bar_hold"])):
        a, b = map(int, before["bar_offsets"][index:index+2])
        if (not np.array_equal(before["event_masks"][a:b], after["event_masks"][a:b])
                or not np.array_equal(before["bar_hold"][index], after["bar_hold"][index])):
            changed.append(index)
    return changed


def audit_candidate(source, candidate, variant, original):
    validate_arrays(candidate)
    mode = variant["condition"]
    local_mode = "bar_permutation" if mode == "temporal_plus_bar_permutation" else mode
    audit = variant["audit"]
    require(audit["mode"] == local_mode and audit["seed"] == variant["seed"], "Mode/seed audit disagreement")
    require(audit["label"] == "lane_layout_diagnostic_not_quality_negative", "Incorrect diagnostic label")
    require(len(candidate["notes"]) == len(source["notes"]), "Note count changed")
    require(note_counter(candidate["notes"], False) == note_counter(source["notes"], False), "Note time/type multiset changed")
    for key in ("event_time_ms", "event_features", "bar_offsets", "bar_features", "bar_bounds_ms", "timing_points"):
        require(np.array_equal(candidate[key], source[key]), f"Lane stage changed {key}")
    cardinality = lambda a: [[int(x).bit_count() for x in row] for row in a["event_masks"]]
    require(cardinality(candidate) == cardinality(source), "Chord/action cardinality changed")
    eligible = list(range(len(source["bar_hold"]))) if local_mode == "global_mirror" else safe_indices(source)
    require(audit["eligible_indices"] == eligible and audit["eligible_bars"] == len(eligible), "Incorrect eligible-bar mask")
    maps = {int(key): tuple(value) for key, value in audit["destination_lane_for_source_lane"].items()}
    require(set(maps) <= set(eligible), "Out-of-scope lane mapping")
    require(all(value in PERMUTATIONS for value in maps.values()), "Mapping is not a nonidentity bijection")
    rng = np.random.default_rng(variant["seed"])
    expected_maps = {}
    for index in eligible:
        if local_mode == "global_mirror":
            expected_maps[index] = MIRROR
        elif local_mode == "bar_mirror":
            if rng.random() < .5:
                expected_maps[index] = MIRROR
        else:
            expected_maps[index] = PERMUTATIONS[int(rng.integers(len(PERMUTATIONS)))]
    require(maps == expected_maps, "Seeded lane mappings do not reproduce")
    require(audit["selected_bar_indices"] == sorted(maps) and audit["selected_bar_count"] == len(maps), "Selection count mismatch")
    notes = source["notes"].copy()
    assignments = np.searchsorted(source["bar_bounds_ms"][:, 0], notes[:, 0], side="right")-1
    for row, index in zip(notes, assignments):
        row[2] = maps.get(int(index), IDENTITY)[int(row[2])]
    require(note_counter(candidate["notes"]) == note_counter(notes), "Candidate does not implement recorded lane mappings")
    if local_mode != "global_mirror":
        require(np.array_equal(candidate["bar_hold"], source["bar_hold"]), "Local transform changed boundary holds")
    changed = changed_bar_indices(source, candidate)
    changed_notes = len(notes)-sum((note_counter(source["notes"]) & note_counter(candidate["notes"])).values())
    require(changed == audit["changed_bar_indices"] and len(changed) == audit["changed_bar_count"], "Changed-bar audit mismatch")
    require(changed_notes == audit["changed_note_count"], "Changed-note audit mismatch")
    require(audit["actual_changed_fraction"] == len(changed)/len(source["bar_hold"]), "Changed-fraction audit mismatch")
    require(audit["actual_changed_note_fraction"] == changed_notes/len(notes), "Changed-note fraction mismatch")
    if local_mode != "global_mirror":
        require(set(changed) <= set(eligible), "Ineligible bar changed")
        require(canonical_key(candidate["notes"]) != canonical_key(original["notes"]), "Unchanged local/combined candidate accepted")
    return {"changed_bars_relative_to_lane_stage_input": len(changed),
            "changed_notes_relative_to_lane_stage_input": changed_notes,
            "actual_changed_bar_fraction_relative_to_lane_stage_input": len(changed)/len(source["bar_hold"]),
            "actual_changed_note_fraction_relative_to_lane_stage_input": changed_notes/len(notes)}


def fraction_summary(rows, source_entries):
    """Equal recordings after variants-within-chart and charts-within-recording."""
    result = {}
    for mode in MODES:
        selected = [row for row in rows if row["condition"] == mode]
        by_chart = defaultdict(list)
        for row in selected:
            by_chart[row["chart_id"]].append(row)
        by_recording = defaultdict(list)
        for values in by_chart.values():
            by_recording[values[0]["recording_id"]].append([
                np.mean([v["actual_changed_bar_fraction_relative_to_lane_stage_input"] for v in values]),
                np.mean([v["actual_changed_note_fraction_relative_to_lane_stage_input"] for v in values]),
            ])
        average = np.mean([np.mean(v, axis=0) for v in by_recording.values()], axis=0) if by_recording else [None, None]
        charts, recordings = set(by_chart), set(by_recording)
        families = {row["family_id"] for row in selected}
        result[mode] = {
            "candidates": len(selected), "charts": len(charts), "recordings": len(recordings), "families": len(families),
            "recording_macro_actual_changed_bar_fraction": None if average[0] is None else float(average[0]),
            "recording_macro_actual_changed_note_fraction": None if average[1] is None else float(average[1]),
            "charts_without_condition": sorted(e["chart_id"] for e in source_entries if e["chart_id"] not in charts),
            "recordings_without_condition": sorted({e["recording_id"] for e in source_entries}-recordings),
            "families_without_condition": sorted({e["family_id"] for e in source_entries}-families),
            "weighting": "variants within chart, charts within recording, equal recordings",
            "reference": "named temporal-shuffle parent" if mode == "temporal_plus_bar_permutation" else "ranked original",
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts/quality_extensions_v1")
    parser.add_argument("--parent", type=Path, default=ROOT/"artifacts/bar_shuffle_v1")
    args = parser.parse_args()
    directory = args.output/"lanes"/args.split
    manifest_path, parent_path = directory/"manifest.json", args.parent/args.split/"candidates.json"
    manifest, parent = read_json(manifest_path), read_json(parent_path)
    require(manifest["split"] == args.split, "Wrong split")
    require(manifest["parent_candidates_sha256"] == sha256(parent_path), "Parent manifest changed")
    for filename, expected in manifest["implementation_sha256"].items():
        require(sha256(filename) == expected, f"Implementation hash mismatch: {filename}")
    reference = {c["chart_id"]: c for c in parent["charts"] if c["variants"]}
    require(len(manifest["entries"]) == len(reference), "Lane cohort size mismatch")
    require({e["chart_id"] for e in manifest["entries"]} == set(reference), "Lane cohort membership mismatch")
    counts, fractions, parent_pairs, fraction_rows = Counter(), defaultdict(list), [], []
    for entry in manifest["entries"]:
        source_entry = reference[entry["chart_id"]]
        for key in ("recording_id", "family_id", "original", "original_sha256"):
            require(entry[key] == source_entry[key], f"Parent identity mismatch: {key}")
        original = load(entry["original"], entry["original_sha256"])
        validate_arrays(original)
        parents = {v["variant_id"]: v for v in source_entry["variants"] if v["condition"] == "100"}
        seen, ids, used_parents = defaultdict(set), set(), set()
        for variant in entry["variants"]:
            require(variant["condition"] in MODES, "Unknown condition")
            require(variant["variant_id"] not in ids, "Duplicate variant ID")
            ids.add(variant["variant_id"])
            candidate = load(variant["path"], variant["sha256"])
            key = canonical_key(candidate["notes"])
            mode = variant["condition"]
            require(key not in seen[mode], "Duplicate canonical content within condition")
            seen[mode].add(key)
            source = original
            if mode == "temporal_plus_bar_permutation":
                parent_id = variant["temporal_parent"]
                require(parent_id in parents and parent_id not in used_parents, "Missing/repeated temporal parent")
                used_parents.add(parent_id)
                source = load(parents[parent_id]["path"], parents[parent_id]["sha256"])
                validate_arrays(source)
                parent_pairs.append({"chart_id": entry["chart_id"], "variant_id": variant["variant_id"], "temporal_parent": parent_id})
            else:
                require(variant["temporal_parent"] is None, "Unexpected temporal parent")
            diagnostic = audit_candidate(source, candidate, variant, original)
            counts[mode] += 1
            fractions[mode].append(diagnostic["actual_changed_bar_fraction_relative_to_lane_stage_input"])
            fraction_rows.append({"condition": mode, **{k:entry[k] for k in ("chart_id", "recording_id", "family_id")}, **diagnostic})
        require(len(seen["global_mirror"]) == 1, "Exactly one global mirror control is required")
    expected_counts = {"charts": len(manifest["entries"]),
        "recordings": len({e["recording_id"] for e in manifest["entries"]}),
        "families": len({e["family_id"] for e in manifest["entries"]}), "variants_by_condition": dict(counts)}
    require(manifest["counts"] == expected_counts, "Manifest counts disagree")
    report = {"status": "passed", "split": args.split, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "audit_script": str(Path(__file__).resolve()), "audit_script_sha256": sha256(__file__),
        "manifest_sha256": sha256(manifest_path), "parent_candidates_sha256": sha256(parent_path),
        "production_transformation_imported": False, "counts": expected_counts,
        "checks": ["all source/candidate and implementation file hashes", "exact original cohort and identities",
                   "independently reconstructed raw-note event masks, offsets and hold carry",
                   "independently derived safe-bar eligibility", "seeded recorded bijections",
                   "exact lane-agnostic note/hold timing multisets and action cardinalities",
                   "unchanged timing features and bounds relative to lane-stage parent",
                   "exact whole-chart mirror including cross-bar holds",
                   "local scope and boundary-hold preservation", "actual changed bars and notes",
                   "canonical uniqueness within chart/condition", "combined candidate named temporal parent"],
        "changed_bar_fraction_relative_to_lane_stage_input": {m:{"mean_over_candidates":float(np.mean(v)), "minimum":min(v), "maximum":max(v)} for m,v in fractions.items()},
        "condition_coverage_and_recording_macro_fractions": fraction_summary(fraction_rows, manifest["entries"]),
        "combined_parent_pairs_verified": len(parent_pairs),
        "interpretation": ["Lane-only changes are diagnostics, not known quality negatives.",
            "Local mirror candidates are conditioned on being changed and unique by retries; they are not an unfiltered Bernoulli sample.",
            "Combined-candidate audit fractions describe the lane stage relative to its shuffled parent, not total change relative to the ranked original.",
            "The common cohort excludes original charts that lacked v1 temporal-shuffle candidates."]}
    destinations = [directory/"transformation_audit.json", args.output/f"{args.split}_lane_independent_audit.json"]
    for path in destinations:
        path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status":report["status"], "counts":expected_counts, "combined_parent_pairs_verified":len(parent_pairs), "output":str(destinations[0])}, indent=2))


if __name__ == "__main__":
    main()
