"""Pinned MuScriptor extraction, independent of every gameplay chart.

The optional dependency is loaded lazily. Raw note times are retained: the
upstream tempo detector, MIDI exporter, and quantization pipeline are not called.
Only cached audio-prefix states are used by the hidden-feature baseline.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np

from music_chart.audio import atomic_json, decode_audio, pool_frames, sha256_file
from music_chart.dataset import normalize_split, read_jsonl


SCHEMA = 1
MODEL_ID = "MuScriptor/muscriptor-medium"
MODEL_REVISION = "f32236969308476e01fd3aae67357de5feb05a2d"
CODE_REVISION = "2d8f3289cd65b743fb2aee9ce78131214a744ca4"
WEIGHTS_SHA256 = "ac80adbdf85d87231735fd948af7013441c0afced316c4e9067fd5d8a7fb97ec"
CONFIG_GIT_BLOB_SHA1 = "3862558703a8c30630ff1149b58e2f070179c774"
ROOT = Path(__file__).resolve().parents[1]


class AMTUnavailable(RuntimeError):
    """An optional, genuine AMT dependency/checkpoint is unavailable."""


def _settings(config: dict) -> dict:
    settings = {
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "code_revision": CODE_REVISION,
        "source_dir": str(ROOT / "vendor" / "muscriptor"),
        "cache_dir": str(ROOT / ".cache" / "huggingface"),
        "hidden_layer": 19, "pool_seconds": .25, "window_seconds": 5.,
        "device": "cuda", "dtype": "float32", "download": False, "num_threads": 4,
        "failure_policy": "raise", "strict_eos": True,
    }
    settings.update(config.get("amt", {}))
    if settings["model_id"] != MODEL_ID:
        raise ValueError("This pinned adapter supports MuScriptor medium only; use the score import for another teacher")
    if settings["revision"] != MODEL_REVISION or settings["code_revision"] != CODE_REVISION:
        raise ValueError("Unverified MuScriptor revision; update and test the adapter before changing its pinned revisions")
    if settings["window_seconds"] != 5.:
        raise ValueError("The published MuScriptor model requires 5-second extraction windows")
    if not 1 <= settings["hidden_layer"] <= 24 or settings["pool_seconds"] <= 0:
        raise ValueError("hidden_layer must be 1..24 and pool_seconds must be positive")
    if settings["failure_policy"] not in ("raise", "record"):
        raise ValueError("failure_policy must be 'raise' or 'record'")
    return settings


def _activate_source(settings: dict) -> Path:
    root = Path(settings["source_dir"]).resolve()
    marker = root / "SOURCE_COMMIT"
    if not marker.is_file() or marker.read_text().strip() != settings["code_revision"]:
        raise AMTUnavailable(f"Pinned MuScriptor source missing or incorrect: {root}")
    # The vendored source remains unmodified. Two small import dependencies live
    # beside it; neither the parent virtualenv nor the user's login is changed.
    for value in (ROOT / "vendor" / "python", root):
        if str(value) not in sys.path:
            sys.path.insert(0, str(value))
    return root


def _source_digest(root: Path) -> str:
    manifest = {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p)
                for p in sorted((root / "muscriptor").rglob("*.py"))}
    if not manifest:
        raise AMTUnavailable("MuScriptor source is empty")
    return _digest(manifest)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _weight_files(settings: dict, download: bool) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download
    explicit = settings.get("weights_path")
    if explicit:
        weight = Path(explicit).resolve()
        model_config = weight.parent / "config.json"
        if not weight.is_file() or not model_config.is_file():
            raise AMTUnavailable("Local weights_path requires model.safetensors and adjacent config.json")
        return weight, model_config
    kwargs = dict(repo_id=settings["model_id"], revision=settings["revision"],
                  cache_dir=settings["cache_dir"], local_files_only=not download)
    try:
        # Local-first never contacts a service or attempts license acceptance.
        weight = Path(hf_hub_download(filename="model.safetensors", **kwargs))
        model_config = Path(hf_hub_download(filename="config.json", **kwargs))
    except Exception as error:
        raise AMTUnavailable(
            "MuScriptor weights are unavailable. Obtain access to "
            "https://huggingface.co/MuScriptor/muscriptor-medium and authenticate "
            "yourself, then retry with amt.download=true, or supply amt.weights_path "
            "and adjacent config.json. The adapter never accepts a license or logs in. "
            f"Underlying error type: {type(error).__name__}."
        ) from error
    return weight, model_config


def check_amt(config: dict, *, download: bool = False) -> dict:
    """Readiness report; local-only by default and never loads model weights."""
    settings = _settings(config)
    result = {"model_id": settings["model_id"], "revision": settings["revision"],
              "code_revision": settings["code_revision"], "ready": False,
              "beat_detection": False, "quantization": False}
    try:
        root = _activate_source(settings)
        import muscriptor
        if not Path(muscriptor.__file__).resolve().is_relative_to(root):
            raise AMTUnavailable("A different MuScriptor package is already imported")
        result["source_sha256"] = _source_digest(root)
        result["dependencies_ready"] = True
        weight, _ = _weight_files(settings, download)
        result.update(ready=True, weights_path=str(weight))
    except (ImportError, AMTUnavailable) as error:
        result["reason"] = str(error)
    return result


def validate_note_events(events: np.ndarray, duration: float) -> np.ndarray:
    """Validate, sort, and copy note estimates; never repair musical timing."""
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be the positive full decoded-audio duration")
    events = np.asarray(events, dtype=np.float32)
    if events.size == 0:
        events = events.reshape(0, 5)
    if events.ndim != 2 or events.shape[1] != 5 or not np.isfinite(events).all():
        raise ValueError("note_events must be finite [notes,5]")
    if len(events):
        onset, length, pitch, program, drum = events.T
        if (onset < 0).any() or (onset >= duration).any() or (length < 0).any():
            raise ValueError("Note onsets/durations fall outside the decoded recording")
        if (onset + length > duration + 1e-4).any():
            raise ValueError("Notes may not extend beyond the decoded recording")
        if (pitch < 0).any() or (pitch > 127).any() or (pitch != np.floor(pitch)).any():
            raise ValueError("Pitch must be an integer in 0..127")
        if (program < 0).any() or (program > 128).any() or (program != np.floor(program)).any():
            raise ValueError("Program must be an integer in 0..128")
        if not np.isin(drum, [0, 1]).all():
            raise ValueError("Drum flag must be 0 or 1")
        if ((program == 128) != (drum == 1)).any():
            raise ValueError("Program 128 is reserved for percussion")
        order = np.lexsort((events[:, 2], events[:, 3], events[:, 0]))
        events = events[order]
    return events.copy()


def events_to_notes(events: Iterable, duration: float, program_lookup) -> tuple[np.ndarray, dict]:
    """Convert official streaming events; only clip the padded recording tail."""
    from muscriptor.events import NoteStartEvent, NoteEndEvent, ProgressEvent
    open_notes, rows = {}, []
    diagnostics = {"tail_onsets_removed": 0, "tail_offsets_clipped": 0}
    for event in events:
        if isinstance(event, ProgressEvent):
            continue
        if isinstance(event, NoteStartEvent):
            if event.index in open_notes:
                raise ValueError("Duplicate open MuScriptor note index")
            open_notes[event.index] = event
        elif isinstance(event, NoteEndEvent):
            start = open_notes.pop(event.start_event_index, None)
            if start is None:
                raise ValueError("MuScriptor note end lacks a matching start")
            if start.start_time >= duration:
                diagnostics["tail_onsets_removed"] += 1
                continue
            end = float(event.end_time)
            if end > duration:
                diagnostics["tail_offsets_clipped"] += 1
                end = duration
            drum = int(start.instrument == "drums")
            program = 128 if drum else program_lookup(start.instrument)
            rows.append([start.start_time, end - start.start_time, start.pitch, program, drum])
        else:
            raise TypeError(f"Unknown MuScriptor stream event: {type(event).__name__}")
    if open_notes:
        raise ValueError("MuScriptor stream ended with unclosed notes")
    return validate_note_events(np.asarray(rows, dtype=np.float32), duration), diagnostics


def audio_prefix_states(transcriber, waveform: np.ndarray, *, hidden_layer: int = 19,
                        pool_seconds: float = .25) -> tuple[np.ndarray, np.ndarray]:
    """Get layer output at audio-prefix positions; no note tokens or chart inputs.

    hidden_layer is one-based (19 means transformer.layers[18]). Final chunks
    are zero-padded to the pretrained five-second window, then padded-time
    frames and duplicate boundary frames are discarded before global pooling.
    """
    import torch
    from torch.nn import functional as F
    model = transcriber._model
    if not 1 <= hidden_layer <= len(model.transformer.layers):
        raise ValueError("Hidden layer outside this backbone")
    sample_rate, window_samples = 16000, 80000
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError("Expected finite, nonempty 16 kHz mono waveform")
    features, times = [], []
    with torch.inference_mode():
        for start in range(0, len(waveform), window_samples):
            chunk = torch.from_numpy(waveform[start:start + window_samples]).to(transcriber._device)[None]
            length = chunk.shape[-1]
            if length < window_samples:
                chunk = F.pad(chunk, (0, window_samples - length))
            attrs = transcriber._build_conditions(chunk, None)
            provider = model.condition_provider
            conditions = provider(provider.tokenize(attrs))
            # LMModel.forward prepends each condition, so their final order is
            # reversed. Compute the span from actual keys, never a magic offset.
            offset = 0
            audio_span = None
            for name, (tensor, _) in reversed(list(conditions.items())):
                if name == "self_wav":
                    audio_span = (offset, tensor.shape[1])
                offset += tensor.shape[1]
            if audio_span is None:
                raise RuntimeError("Pinned backbone did not produce its audio condition")
            captured = []
            hook = model.transformer.layers[hidden_layer - 1].register_forward_hook(
                lambda _module, _inputs, output: captured.append(output.detach()))
            try:
                bos = torch.full((1, 1), model.initial_token_id,
                                 device=transcriber._device, dtype=torch.long)
                with model.autocast:
                    model(bos, conditions, first_step=True)
            finally:
                hook.remove()
            if len(captured) != 1:
                raise RuntimeError("Expected one audio-prefix forward pass")
            first, count = audio_span
            frames = captured[0][0, first:first + count].float().cpu().numpy()
            local_times = np.arange(count, dtype=np.float64) / 100.
            keep = local_times < length / sample_rate
            features.append(frames[keep])
            times.append(start / sample_rate + local_times[keep])
    return pool_frames(np.concatenate(features), np.concatenate(times),
                       len(waveform) / sample_rate, pool_seconds)


class MuScriptorBackend:
    """Frozen pinned medium checkpoint, with score and/or hidden-view extraction."""
    def __init__(self, config: dict):
        import torch
        self.settings = settings = _settings(config)
        if int(settings["num_threads"]) < 1:
            raise ValueError("AMT num_threads must be positive")
        torch.set_num_threads(int(settings["num_threads"]))
        root = _activate_source(settings)
        try:
            import muscriptor
            from muscriptor import TranscriptionModel
        except ImportError as error:
            raise AMTUnavailable("Install the isolated dependencies documented in docs/amt.md") from error
        if not Path(muscriptor.__file__).resolve().is_relative_to(root):
            raise AMTUnavailable("A different MuScriptor package is already imported")
        weights, config_path = _weight_files(settings, bool(settings["download"]))
        weight_hash = sha256_file(weights)
        config_bytes = config_path.read_bytes()
        config_blob = hashlib.sha1(b"blob " + str(len(config_bytes)).encode() + b"\0" + config_bytes).hexdigest()
        if weight_hash != WEIGHTS_SHA256 or config_blob != CONFIG_GIT_BLOB_SHA1:
            raise ValueError("Local MuScriptor files do not match the pinned repository revision")
        architecture = json.loads(config_path.read_text())
        if architecture.get("dim") != 1024 or architecture.get("num_layers") != 24:
            raise ValueError("This baseline requires the verified medium architecture (24 layers, width 1024)")
        if settings["device"].startswith("cuda") and not torch.cuda.is_available():
            raise AMTUnavailable("CUDA requested for MuScriptor but unavailable")
        self.transcriber = TranscriptionModel.load_model(
            weights_path=weights, device=settings["device"], dtype=settings["dtype"])
        self.transcriber._model.eval().requires_grad_(False)
        self.progress_callback = None
        autocast = self.transcriber._model.autocast
        self.fingerprint = {
            "schema": SCHEMA, "backend": "muscriptor_audio_prefix_and_raw_notes",
            "model_id": settings["model_id"], "model_revision": settings["revision"],
            "weights_sha256": weight_hash, "model_config_sha256": sha256_file(config_path),
            "model_config_git_blob_sha1": config_blob, "pinned_file_hashes_verified": True,
            "code_revision": settings["code_revision"], "source_sha256": _source_digest(root),
            "adapter_sha256": sha256_file(Path(__file__)), "torch_version": torch.__version__,
            "hidden_layer_one_based": settings["hidden_layer"], "feature_dim": 1024,
            "pool_seconds": settings["pool_seconds"], "sample_rate": 16000,
            "window_seconds": 5., "dtype": settings["dtype"], "device": settings["device"],
            "effective_autocast_dtype": str(getattr(autocast, "dtype", None)),
            "effective_autocast_enabled": bool(getattr(autocast, "enabled", False)),
            "torch_num_threads": torch.get_num_threads(),
            "sampling": False, "prelude_forcing": True, "strict_eos": settings["strict_eos"],
            "generation_batch_size": 1, "cfg_coefficient": 1.0,
            "maximum_generated_tokens_per_window": 2000,
            "beat_detection": False, "note_quantization": False, "onset_delay_correction": False,
            "hidden_tail_policy": "pad_to_5s_trim_padded_time_and_duplicate_boundaries",
            "note_tail_policy": "discard_onsets_outside_audio_clip_offsets_to_audio_end",
        }

    def extract(self, waveform: np.ndarray, views: tuple[str, ...]) -> dict:
        import torch
        from muscriptor.events import ProgressEvent
        result = {"duration": len(waveform) / 16000}
        with torch.inference_mode():
            if "S" in views:
                events = self.transcriber.transcribe(
                    (torch.from_numpy(waveform), 16000), use_sampling=False,
                    prelude_forcing=True, batch_size=1,
                    no_eos_is_ok=not self.settings["strict_eos"])
                def monitored_events():
                    for event in events:
                        if isinstance(event, ProgressEvent) and self.progress_callback:
                            self.progress_callback({"stage": "transcription", "chunks_completed": event.completed,
                                                    "chunks_total": event.total})
                        yield event
                notes, diagnostics = events_to_notes(
                    monitored_events(), result["duration"], self.transcriber._program_for_instrument)
                result.update(note_events=notes, diagnostics=diagnostics)
            if "H" in views:
                if self.progress_callback:
                    self.progress_callback({"stage": "hidden_features"})
                features, times = audio_prefix_states(
                    self.transcriber, waveform, hidden_layer=self.settings["hidden_layer"],
                    pool_seconds=self.settings["pool_seconds"])
                result.update(features=features, times=times)
        return result


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _records(config: dict, split: str, limit: int | None) -> list[dict]:
    split = normalize_split(split)
    if split not in ("train", "validation", "test", "all"):
        raise ValueError("Unknown split")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    values = read_jsonl(Path(config["data"]["processed_dir"]) / "recordings.jsonl")
    values = sorted((r for r in values if split == "all" or normalize_split(r["split"]) == split),
                    key=lambda r: r["recording_id"])
    return values if limit is None else values[:limit]


def _validate_hidden(features, times, duration: float) -> tuple[np.ndarray, np.ndarray]:
    features, times = np.asarray(features, np.float32), np.asarray(times, np.float32)
    if features.ndim != 2 or not len(features) or times.shape != (len(features),):
        raise ValueError("Hidden features require [time,dimension] and [time] timestamps")
    if not np.isfinite(features).all() or not np.isfinite(times).all():
        raise ValueError("Nonfinite hidden features")
    if (times < 0).any() or (times >= duration).any() or (np.diff(times) <= 0).any():
        raise ValueError("Hidden timestamps must increase strictly within the full recording")
    return features, times


def _matching_cache(path: Path, record: dict, fingerprint: dict) -> bool:
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        if metadata.get("audio_sha256") != record["audio_sha256"]:
            raise ValueError(f"Stale audio identity in AMT cache: {path}")
        if metadata.get("extractor_fingerprint") != fingerprint:
            raise ValueError(f"AMT cache settings changed: {path}; choose a new view_cache_dir")
        if metadata.get("status") == "failed":
            return False  # retry explicitly failed extractions
        if metadata.get("status") != "ok":
            raise ValueError(f"Invalid cache status: {path}")
        duration = float(data["duration"])
        if "note_events" in data:
            validate_note_events(data["note_events"], duration)
        else:
            _validate_hidden(data["features"], data["times"], duration)
    return True


def extract_amt(config: dict, *, split: str = "train", limit: int | None = None,
                views: Iterable[str] = ("S", "H"), backend=None) -> dict:
    """Extract full recordings. ``backend`` injection is for explicit unit tests.

    Global setup failures raise before producing any cache. With failure_policy
    'record', individual recording failures are retained as explicit missing
    views; 'raise' is the default. No source chart is read by this function.
    """
    settings = _settings(config)
    views = tuple(sorted(set(views)))
    if not views or set(views) - {"S", "H"}:
        raise ValueError("AMT extraction views must be S and/or H")
    records = _records(config, split, limit)
    backend = backend or MuScriptorBackend(config)
    fingerprint = dict(backend.fingerprint)
    root = Path(config["data"]["view_cache_dir"])
    manifest_path = root / "amt_extraction.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["extractor_fingerprint"] != fingerprint:
            raise ValueError("AMT extraction manifest differs; use another view_cache_dir")
    atomic_json(manifest_path, {"schema": SCHEMA, "extractor_fingerprint": fingerprint})
    report = {"split": split, "requested": len(records), "views": list(views),
              "completed": 0, "resumed": 0, "failures": [],
              "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
              "elapsed_seconds": 0., "decoded_audio_seconds": 0., "note_events": 0,
              "hidden_frames": 0}
    started = time.monotonic()
    for record_number, record in enumerate(records):
        rid = record["recording_id"]
        paths = {view: root / ("scores" if view == "S" else "hidden") / f"{rid}.npz" for view in views}
        pending = tuple(view for view, path in paths.items()
                        if not _matching_cache(path, record, fingerprint))
        if not pending:
            report["resumed"] += 1
            continue
        duration = 0.
        record_started = time.monotonic()
        last_update = [0.]
        def progress(update):
            now = time.monotonic()
            if now - last_update[0] < 5 and update.get("chunks_completed") != update.get("chunks_total"):
                return
            last_update[0] = now
            atomic_json(root / "amt_progress.json", {
                "pid": os.getpid(), "recording_id": rid, "recording_number": record_number + 1,
                "requested": len(records), "completed": report["completed"], "resumed": report["resumed"],
                "elapsed_seconds": now - started, "recording_elapsed_seconds": now - record_started,
                "updated_utc": datetime.now(timezone.utc).isoformat(), **update,
            })
        if hasattr(backend, "progress_callback"):
            backend.progress_callback = progress
        progress({"stage": "decoding_audio"})
        try:
            if sha256_file(record["audio_path"]) != record["audio_sha256"]:
                raise ValueError("Source audio changed since the frozen manifest")
            waveform = decode_audio(record["audio_path"], 16000)
            duration = len(waveform) / 16000
            result = backend.extract(waveform, pending)
            if abs(float(result["duration"]) - duration) > 1e-5:
                raise ValueError("Backend duration differs from complete decoded recording")
            metadata = {"schema": SCHEMA, "recording_id": rid, "audio_sha256": record["audio_sha256"],
                        "status": "ok", "extractor_fingerprint": fingerprint,
                        "diagnostics": result.get("diagnostics", {})}
            arrays = {}
            if "S" in pending:
                arrays["S"] = {"note_events": validate_note_events(result["note_events"], duration)}
            if "H" in pending:
                features, times = _validate_hidden(result["features"], result["times"], duration)
                if features.shape[1] != fingerprint["feature_dim"]:
                    raise ValueError("Hidden dimension differs from extractor fingerprint")
                with np.errstate(over="ignore"):
                    compact = features.astype(np.float16)
                if not np.isfinite(compact).all():
                    raise ValueError("Hidden features overflow the FP16 cache format")
                arrays["H"] = {"features": compact, "times": times}
            for view in pending:
                _atomic_npz(paths[view], **arrays[view], duration=np.asarray(duration, dtype=np.float64),
                            metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
            report["completed"] += 1
            report["decoded_audio_seconds"] += duration
            report["note_events"] += len(arrays.get("S", {}).get("note_events", []))
            report["hidden_frames"] += len(arrays.get("H", {}).get("features", []))
            print(json.dumps({"event": "recording_complete", "recording_id": rid,
                              "completed": report["completed"], "resumed": report["resumed"],
                              "requested": len(records), "duration_seconds": duration,
                              "elapsed_seconds": time.monotonic() - record_started,
                              "notes": len(arrays.get("S", {}).get("note_events", [])),
                              "hidden_frames": len(arrays.get("H", {}).get("features", []))}), flush=True)
        except Exception as error:
            report["failures"].append({"recording_id": rid, "error_type": type(error).__name__,
                                       "message": str(error)[:1000]})
            progress({"stage": "failed", "error_type": type(error).__name__})
            if settings["failure_policy"] == "raise":
                atomic_json(root / "amt_last_report.json", report)
                raise
            meta = {"schema": SCHEMA, "recording_id": rid, "audio_sha256": record["audio_sha256"],
                    "status": "failed", "extractor_fingerprint": fingerprint,
                    "error_type": type(error).__name__}
            for view in pending:
                empty = {"note_events": np.empty((0, 5), np.float32)} if view == "S" else {
                    "features": np.empty((0, fingerprint["feature_dim"]), np.float16),
                    "times": np.empty(0, np.float32)}
                _atomic_npz(paths[view], **empty, duration=np.asarray(duration, dtype=np.float64),
                            metadata=np.asarray(json.dumps(meta, sort_keys=True)))
        report["elapsed_seconds"] = time.monotonic() - started
        atomic_json(root / "amt_last_report.json", report)
    report["elapsed_seconds"] = time.monotonic() - started
    progress_final = {"stage": "complete" if not report["failures"] else "complete_with_failures", **report}
    atomic_json(root / "amt_progress.json", progress_final)
    atomic_json(root / "amt_last_report.json", report)
    return report


def import_scores(config: dict, input_dir: str | Path, *, split: str = "train",
                  limit: int | None = None) -> dict:
    """Import explicit estimated notes, retaining teacher and source provenance.

    Input files are <recording_id>.json with audio_sha256, duration, note_events,
    and extractor_fingerprint (a nonempty mapping identifying the AMT model).
    Input is not assumed to be ground truth. No MIDI quantization is performed.
    """
    source = Path(input_dir)
    records = _records(config, split, limit)
    root = Path(config["data"]["view_cache_dir"])
    prepared = []
    for record in records:
        path = source / f"{record['recording_id']}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("audio_sha256") != record["audio_sha256"]:
            raise ValueError(f"Imported transcription belongs to different audio: {path}")
        teacher = value.get("extractor_fingerprint")
        if not isinstance(teacher, dict) or not teacher:
            raise ValueError("Imported scores must declare their extractor_fingerprint")
        if sha256_file(record["audio_path"]) != record["audio_sha256"]:
            raise ValueError("Source audio changed since manifest")
        duration = len(decode_audio(record["audio_path"], 16000)) / 16000
        if abs(float(value["duration"]) - duration) > .001:
            raise ValueError("Imported duration must cover the complete decoded recording")
        notes = validate_note_events(value["note_events"], duration)
        fingerprint = {"backend": "normalized_note_import", "schema": SCHEMA, "teacher": teacher}
        destination = root / "scores" / f"{record['recording_id']}.npz"
        matched = _matching_cache(destination, record, fingerprint)
        if matched:
            with np.load(destination, allow_pickle=False) as existing:
                metadata = json.loads(str(existing["metadata"].item()))
            if metadata.get("source_json_sha256") != sha256_file(path):
                raise ValueError("Imported source JSON changed; choose a new view_cache_dir")
        prepared.append((record, notes, duration, fingerprint, destination, matched, path))
    teacher_fingerprints = {_digest(item[3]) for item in prepared}
    if len(teacher_fingerprints) > 1:
        raise ValueError("Do not mix transcription teachers in one import")
    for record, notes, duration, fingerprint, destination, matched, path in prepared:
        if matched:
            continue
        meta = {"schema": SCHEMA, "recording_id": record["recording_id"],
                "audio_sha256": record["audio_sha256"], "status": "ok",
                "extractor_fingerprint": fingerprint, "source_json_sha256": sha256_file(path)}
        _atomic_npz(destination, note_events=notes, duration=np.asarray(duration, np.float64),
                    metadata=np.asarray(json.dumps(meta, sort_keys=True)))
    report = {"requested": len(prepared), "imported": sum(not x[5] for x in prepared),
              "resumed": sum(x[5] for x in prepared), "split": split}
    atomic_json(root / "score_import_report.json", report)
    return report
