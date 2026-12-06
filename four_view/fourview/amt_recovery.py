"""Versioned AMT recovery without changing the pinned primary extractor.

Primary successes are immutable inputs to an adaptive pipeline. Retries remain
greedy, sequential and strict-EOS; impossible negative intervals are quarantined
under a small, fixed budget, never retimed into invented notes.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import inspect
import json
import math
from pathlib import Path
import shutil

import numpy as np

from music_chart.audio import sha256_file
from . import amt
from .status_io import atomic_json


RECOVERY_POLICY = {
    "version": "adaptive_strict_constrained_v1",
    "primary_max_tokens": 2000,
    "eos_retry_max_tokens": [4000, 8000],
    "note_validation_retry_max_tokens": [2000],
    "eos_retry_decoder": "monotone_time_unique_note_actions_v1",
    "note_validation_retry_decoder": "unchanged_primary_greedy_decoder",
    "strict_eos": True,
    "sampling": False,
    "prelude_forcing": True,
    "batch_size": 1,
    "cfg_coefficient": 1.0,
    "negative_interval_policy": "drop_and_record_exact_pairs_never_retime",
    "maximum_negative_intervals": 10,
    "maximum_negative_fraction": 0.01,
    "zero_duration_policy": "preserve",
    "other_invalid_events": "raise",
    "hidden_features": "independent_primary_audio_prefix_extraction",
    "reuse": "verified_primary_success_arrays_unchanged_with_lineage",
}


class RecoveryRejected(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def recovery_fingerprint(primary_fp):
    constraints_path = Path(__file__).with_name("amt_constraints.py")
    if not constraints_path.is_file():
        raise RuntimeError("Constrained-decoder source is required before freezing recovery provenance")
    return {
        **copy.deepcopy(primary_fp),
        "backend": "muscriptor_adaptive_strict_recovery",
        "primary_extractor": copy.deepcopy(primary_fp),
        "recovery_policy": copy.deepcopy(RECOVERY_POLICY),
        "recovery_adapter_sha256": sha256_file(__file__),
        "constraints_source_sha256": sha256_file(constraints_path),
        "maximum_generated_tokens_per_window": max(RECOVERY_POLICY["eos_retry_max_tokens"]),
    }


@contextmanager
def generation_budget(transcriber, budget, *, capture_tokens=True):
    """Override both generation and strict-EOS budgets; record every raw token.

    Consume the full transcription iterator inside this context. A bound-method
    signature is used so positional and keyword calls have identical behavior.
    The original model and stream methods are restored even on exceptions.
    """
    if budget not in (2000, 4000, 8000):
        raise ValueError("Recovery budget must be 2000, 4000 or 8000")
    original_stream = transcriber._generate_token_stream
    original_generate = transcriber._model.generate
    signature = inspect.signature(original_stream)
    diagnostics = {"max_tokens": budget, "chunks": []}

    def budgeted_stream(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        required = {"batch_size": 1, "use_sampling": False, "cfg_coef": 1.0,
                    "no_eos_is_ok": False, "prelude_forcing": True, "beam_size": 1}
        for name, expected in required.items():
            if bound.arguments.get(name) != expected:
                raise ValueError(f"Recovery requires {name}={expected!r}")
        bound.arguments["max_gen_len"] = budget
        return original_stream(*bound.args, **bound.kwargs)

    def recorded_generate(*args, **kwargs):
        prompt = kwargs.get("prompt")
        chunk = {"chunk_index": len(diagnostics["chunks"]),
                 "max_tokens": kwargs.get("max_gen_len"),
                 "forced_prompt_tokens": 0 if prompt is None else int(prompt.shape[-1]),
                 "token_count": 0, "eos_emitted": False}
        if capture_tokens:
            chunk["tokens"] = []
        diagnostics["chunks"].append(chunk)
        for step in original_generate(*args, **kwargs):
            values = step.detach().cpu().reshape(-1).tolist()
            if len(values) != 1:
                raise ValueError("Recovery token recorder requires batch size one")
            token = int(values[0])
            chunk["token_count"] += 1
            if token == transcriber._tokenizer.eos_id:
                chunk["eos_emitted"] = True
            if capture_tokens:
                chunk["tokens"].append(token)
            yield step

    transcriber._generate_token_stream = budgeted_stream
    transcriber._model.generate = recorded_generate
    try:
        yield diagnostics
    finally:
        transcriber._generate_token_stream = original_stream
        transcriber._model.generate = original_generate


def events_to_recovered_notes(events, duration, program_lookup):
    """Convert raw events, with bounded quarantine of negative note intervals.

    Returns (notes, diagnostics). ``raw_rows`` stores original onset/end pairs
    before clipping or quarantine, with columns onset,end,pitch,program,drum.
    Store these rows in a separate diagnostic artifact, not training metadata.
    """
    from muscriptor.events import NoteStartEvent, NoteEndEvent, ProgressEvent

    diagnostics = {"tail_onsets_removed": 0, "tail_offsets_clipped": 0,
                   "in_range_pairs": 0, "negative_intervals_dropped": 0,
                   "negative_fraction": 0.0, "negative_rows": [], "raw_rows": [],
                   "raw_row_columns": ["onset", "end", "pitch", "program", "drum"]}
    if not math.isfinite(duration) or duration <= 0:
        raise RecoveryRejected("Invalid complete-audio duration", diagnostics)
    open_notes, rows = {}, []
    for event in events:
        if isinstance(event, ProgressEvent):
            continue
        if isinstance(event, NoteStartEvent):
            if event.index in open_notes:
                raise RecoveryRejected("Duplicate open MuScriptor note index", diagnostics)
            open_notes[event.index] = event
            continue
        if not isinstance(event, NoteEndEvent):
            raise RecoveryRejected(f"Unknown stream event: {type(event).__name__}", diagnostics)
        start = open_notes.pop(event.start_event_index, None)
        if start is None:
            raise RecoveryRejected("Note end lacks matching start", diagnostics)
        onset, raw_end = float(start.start_time), float(event.end_time)
        if not math.isfinite(onset) or not math.isfinite(raw_end) or onset < 0 or raw_end < 0:
            raise RecoveryRejected("Nonfinite or negative note onset/end", diagnostics)
        if onset >= duration:
            diagnostics["tail_onsets_removed"] += 1
            continue
        drum = int(start.instrument == "drums")
        program = 128 if drum else program_lookup(start.instrument)
        pitch = start.pitch
        if not (np.isfinite(pitch) and 0 <= pitch <= 127 and pitch == int(pitch)):
            raise RecoveryRejected("Invalid pitch", diagnostics)
        if not (np.isfinite(program) and 0 <= program <= 128 and program == int(program)
                and (program == 128) == bool(drum)):
            raise RecoveryRejected("Invalid program/drum identity", diagnostics)
        raw_row = [onset, raw_end, int(pitch), int(program), drum]
        diagnostics["raw_rows"].append(raw_row)
        diagnostics["in_range_pairs"] += 1
        end = raw_end
        if end > duration:
            diagnostics["tail_offsets_clipped"] += 1
            end = duration
        if end < onset:
            diagnostics["negative_rows"].append({"note_index": start.index, "row": raw_row})
            diagnostics["negative_intervals_dropped"] += 1
            continue
        rows.append([onset, end - onset, pitch, program, drum])
    if open_notes:
        raise RecoveryRejected("Stream ended with unclosed notes", diagnostics)
    count = diagnostics["negative_intervals_dropped"]
    fraction = count / max(1, diagnostics["in_range_pairs"])
    diagnostics["negative_fraction"] = fraction
    if count > RECOVERY_POLICY["maximum_negative_intervals"] or fraction > RECOVERY_POLICY["maximum_negative_fraction"]:
        raise RecoveryRejected("Negative-note quarantine budget exceeded", diagnostics)
    try:
        notes = amt.validate_note_events(np.asarray(rows, dtype=np.float32), duration)
    except ValueError as error:
        raise RecoveryRejected(str(error), diagnostics) from error
    return notes, diagnostics


def _cache_path(root, record, view):
    if view not in ("S", "H"):
        raise ValueError("Recovery cache view must be S or H")
    return Path(root) / ("scores" if view == "S" else "hidden") / f"{record['recording_id']}.npz"


def matching_recovery_cache(root, record, view, fingerprint):
    path = _cache_path(root, record, view)
    if not amt._matching_cache(path, record, fingerprint):
        return False
    with np.load(path, allow_pickle=False) as cached:
        metadata = json.loads(str(cached["metadata"].item()))
        if metadata.get("recording_id") != record["recording_id"] or not metadata.get("recovery"):
            raise ValueError(f"Missing recovery identity/lineage: {path}")
    return True


def write_recovery_cache(root, record, view, fingerprint, arrays, duration, *, route,
                         diagnostics=None, lineage=None):
    if view == "S":
        values = {"note_events": amt.validate_note_events(arrays["note_events"], duration)}
    elif view == "H":
        features, times = amt._validate_hidden(arrays["features"], arrays["times"], duration)
        if features.shape != (math.ceil(duration / fingerprint["pool_seconds"]), fingerprint["feature_dim"]):
            raise ValueError("Hidden feature coverage/dimension mismatch")
        with np.errstate(over="ignore"):
            compact = features.astype(np.float16)
        if not np.isfinite(compact).all():
            raise ValueError("Hidden features overflow FP16")
        values = {"features": compact, "times": times}
    else:
        raise ValueError("Recovery view must be S or H")
    metadata = {"schema": 1, "recording_id": record["recording_id"],
                "audio_sha256": record["audio_sha256"], "status": "ok",
                "extractor_fingerprint": fingerprint, "diagnostics": diagnostics or {},
                "recovery": {"route": route, **(lineage or {})}}
    path = _cache_path(root, record, view)
    amt._atomic_npz(path, **values, duration=np.asarray(duration, np.float64),
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)))
    return path


def stage_primary_cache(source_root, destination_root, records, primary_fp, fingerprint):
    """Copy verified successes into a new policy cache, preserving array values."""
    source_root, destination_root = Path(source_root).resolve(), Path(destination_root).resolve()
    if source_root == destination_root:
        raise ValueError("Recovery must use a separate cache directory")
    if fingerprint.get("primary_extractor") != primary_fp:
        raise ValueError("Recovery fingerprint does not bind this primary extractor")
    primary_manifest = json.loads((source_root / "amt_extraction.json").read_text(encoding="utf-8"))
    if primary_manifest["extractor_fingerprint"] != primary_fp:
        raise ValueError("Primary extraction manifest changed")
    destination_root.mkdir(parents=True, exist_ok=True)
    manifest_path = destination_root / "amt_extraction.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8"))["extractor_fingerprint"] != fingerprint:
        raise ValueError("Recovery policy changed; choose a new view_cache_dir")
    atomic_json(manifest_path, {"schema": 1, "extractor_fingerprint": fingerprint})
    copied_visuals = 0
    for source in (source_root / "visual").rglob("*"):
        if not source.is_file():
            continue
        destination = destination_root / source.relative_to(source_root)
        if destination.exists():
            if sha256_file(destination) != sha256_file(source):
                raise ValueError(f"Recovery visual cache differs: {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied_visuals += 1
    result = {"primary_copied": {"S": 0, "H": 0}, "already_present": {"S": 0, "H": 0},
              "pending": {"S": [], "H": []}, "visual_files_copied": copied_visuals}
    for record in records:
        for view in ("S", "H"):
            if matching_recovery_cache(destination_root, record, view, fingerprint):
                result["already_present"][view] += 1
                continue
            source = _cache_path(source_root, record, view)
            if not amt._matching_cache(source, record, primary_fp):
                result["pending"][view].append(record["recording_id"])
                continue
            with np.load(source, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            metadata = json.loads(str(arrays["metadata"].item()))
            if metadata.get("recording_id") != record["recording_id"]:
                raise ValueError(f"Primary recording identity changed: {source}")
            write_recovery_cache(destination_root, record, view, fingerprint, arrays, float(arrays["duration"]),
                                 route="primary_reuse", diagnostics=metadata.get("diagnostics", {}),
                                 lineage={"primary_cache_path": str(source), "primary_cache_sha256": sha256_file(source),
                                          "primary_extractor": primary_fp})
            result["primary_copied"][view] += 1
    return result
