"""Deterministic whole-recording onset-pattern retrieval, without fitting.

Audio spectral flux and chart note-head counts share the original millisecond
time axis. Each curve is smoothed and normalized independently. No chart timing
is estimated, and no paired audio duration is read when representing a chart.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from .audio import atomic_json, decode_audio, sha256_file
from .dataset import normalize_split, read_jsonl
from .evaluate import balanced_gallery_metrics, family_bootstrap, retrieval_metrics


FEATURE_CONFIG = {
    "schema": 1,
    "algorithm": "mean_positive_log_spectral_flux_v1",
    "sample_rate": 24000,
    "n_fft": 1024,
    "hop_samples": 480,
    "log_gamma": 10.0,
    "window": "symmetric_hann",
    "frame_origin": "centered_at_integer_hops_from_audio_time_zero",
    "boundary": "zero_padding",
    "first_flux": "zero",
    "magnitude_scale": "divide_by_window_sum",
}


def extraction_fingerprint():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg must be on PATH for onset extraction")
    version = subprocess.run([ffmpeg, "-version"], capture_output=True,
                             text=True, check=True).stdout.splitlines()[0]
    return {**FEATURE_CONFIG, "numpy_version": np.__version__,
            "decoder_version": version, "code_sha256": sha256_file(__file__)}


def spectral_flux(waveform, *, n_fft=1024, hop_samples=480, log_gamma=10.0):
    """Positive log-spectral changes at centers 0, hop, 2*hop, ... samples."""
    wave = np.asarray(waveform, dtype=np.float64)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Audio must be a nonempty finite mono waveform")
    if n_fft < 2 or n_fft % 2 or hop_samples < 1 or log_gamma <= 0:
        raise ValueError("Invalid spectral-flux parameters")
    n_frames = max(1, math.ceil(len(wave) / hop_samples))
    padded = np.pad(wave, (n_fft // 2, n_fft // 2))
    window = np.hanning(n_fft)
    window_sum = window.sum()
    if window_sum <= 0:
        raise ValueError("STFT window has zero mass")
    flux = np.zeros(n_frames, dtype=np.float64)
    previous = None
    offsets = np.arange(n_fft)
    # Bounded temporary arrays avoid materializing an entire recording's STFT.
    for start in range(0, n_frames, 256):
        frame_ids = np.arange(start, min(start + 256, n_frames))
        frames = padded[frame_ids[:, None] * hop_samples + offsets[None, :]]
        spectrum = np.log1p(log_gamma * np.abs(np.fft.rfft(frames * window)) / window_sum)
        delta = np.diff(spectrum, axis=0, prepend=spectrum[:1] if previous is None else previous[None])
        flux[frame_ids] = np.maximum(delta, 0).mean(axis=1)
        previous = spectrum[-1]
    flux[0] = 0.0
    return flux.astype(np.float32)


def _validate_cached_curve(curve, metadata, recording_id):
    if curve.ndim != 1 or not len(curve) or not np.isfinite(curve).all() or np.any(curve < 0):
        raise ValueError(f"Invalid onset cache for {recording_id}")
    samples = metadata.get("decoded_samples", 0)
    if not isinstance(samples, int) or samples < 1:
        raise ValueError(f"Invalid sample coverage in onset cache for {recording_id}")
    if len(curve) != math.ceil(samples / FEATURE_CONFIG["hop_samples"]):
        raise ValueError(f"Incomplete timeline in onset cache for {recording_id}")


def audio_envelope(recording, cache_dir, fingerprint):
    """Read a matching cache or extract; source changes never pass silently."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rid = recording["recording_id"]
    actual_sha = sha256_file(recording["audio_path"])
    if actual_sha != recording["audio_sha256"]:
        raise ValueError(f"Source audio changed since preprocessing: {rid}")
    path = cache_dir / f"{rid}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as values:
            curve = np.array(values["envelope"], dtype=np.float32)
            metadata = json.loads(str(values["metadata"].item()))
        if (metadata.get("audio_sha256") == actual_sha and
                metadata.get("recording_id") == rid and metadata.get("extraction") == fingerprint):
            _validate_cached_curve(curve, metadata, rid)
            return curve, True
    wave = decode_audio(recording["audio_path"], FEATURE_CONFIG["sample_rate"])
    curve = spectral_flux(wave, n_fft=FEATURE_CONFIG["n_fft"],
                          hop_samples=FEATURE_CONFIG["hop_samples"], log_gamma=FEATURE_CONFIG["log_gamma"])
    metadata = {"recording_id": rid, "audio_sha256": actual_sha, "extraction": fingerprint,
                "decoded_samples": len(wave), "duration_seconds": len(wave) / FEATURE_CONFIG["sample_rate"]}
    _validate_cached_curve(curve, metadata, rid)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, envelope=curve, metadata=json.dumps(metadata, sort_keys=True))
    temporary.replace(path)
    return curve, False


def chart_head_envelope(notes, *, hop_seconds=0.02):
    """One count per tap/hold head; duration comes solely from chart events."""
    notes = np.asarray(notes, dtype=np.float64)
    if notes.ndim != 2 or notes.shape[1] != 4 or not len(notes) or not np.isfinite(notes).all():
        raise ValueError("Chart notes must be nonempty finite [N,4] start/end/lane/type rows")
    if not math.isfinite(hop_seconds) or hop_seconds <= 0:
        raise ValueError("hop_seconds must be positive and finite")
    starts, ends, lanes, types = notes.T
    if (np.any(starts < 0) or np.any(lanes != np.floor(lanes)) or
            np.any((lanes < 0) | (lanes > 3)) or np.any(~np.isin(types, [0, 1]))):
        raise ValueError("Invalid native 4K note fields")
    if np.any((types == 1) & (ends < starts)):
        raise ValueError("Hold ends must not precede their starts")
    # Hold tails determine silence extent, but never add onset pulses.
    extent_ms = max(starts.max(), np.max(np.where(types == 1, ends, starts)))
    n = math.ceil(extent_ms / (hop_seconds * 1000)) + 1
    indices = np.floor(starts / (hop_seconds * 1000) + 0.5).astype(np.int64)
    result = np.zeros(n, dtype=np.float64)
    np.add.at(result, indices, 1.0)
    return result


def smooth_envelope(curve, *, smooth_ms=40.0, hop_seconds=0.02):
    """Zero-boundary Gaussian smoothing, retaining the nonnegative-time tail."""
    curve = np.asarray(curve, dtype=np.float64)
    if curve.ndim != 1 or not len(curve) or not np.isfinite(curve).all() or np.any(curve < 0):
        raise ValueError("Envelope must be a nonempty, finite, nonnegative vector")
    if not math.isfinite(smooth_ms) or smooth_ms < 0 or not math.isfinite(hop_seconds) or hop_seconds <= 0:
        raise ValueError("Invalid smoothing parameters")
    if smooth_ms == 0:
        return curve.copy()
    sigma = smooth_ms / (1000 * hop_seconds)
    radius = max(1, math.ceil(4 * sigma))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    # 'full' keeps energy after a curve's last sample. Negative time is excluded
    # consistently for both modalities. Appending zeros cannot change scores.
    return np.convolve(curve, kernel, mode="full")[radius:]


def cosine_scores(audio_curves, chart_curves, *, smooth_ms=40.0, hop_seconds=0.02):
    if not audio_curves or not chart_curves:
        raise ValueError("Retrieval needs both audio and chart curves")
    curves = [smooth_envelope(c, smooth_ms=smooth_ms, hop_seconds=hop_seconds)
              for c in [*audio_curves, *chart_curves]]
    norms = np.array([np.linalg.norm(c) for c in curves])
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("Zero-energy onset envelope; the recording/chart cannot be silently omitted")
    width = max(map(len, curves))
    padded = np.zeros((len(curves), width), dtype=np.float64)
    for index, (curve, norm) in enumerate(zip(curves, norms)):
        padded[index, :len(curve)] = curve / norm
    n = len(audio_curves)
    # Padding width has no effect on individual normalized pair similarities.
    return np.clip(padded[:n] @ padded[n:].T, 0.0, 1.0)


def _selected_manifests(config, split):
    split = normalize_split(split)
    processed = Path(config["data"]["processed_dir"])
    recordings = sorted([r for r in read_jsonl(processed / "recordings.jsonl")
                         if split == "all" or normalize_split(r["split"]) == split],
                        key=lambda r: r["recording_id"])
    if not recordings:
        raise ValueError(f"No recordings in split {split!r}")
    ids = {r["recording_id"] for r in recordings}
    charts = sorted([c for c in read_jsonl(processed / "charts.jsonl") if c["recording_id"] in ids],
                    key=lambda c: c["chart_id"])
    if {c["recording_id"] for c in charts} != ids:
        raise ValueError("Every selected recording must have at least one chart")
    return processed, recordings, charts


def cache_envelopes(config, *, split="all", cache_dir="artifacts/audio/onset-v1"):
    processed, recordings, charts = _selected_manifests(config, split)
    cache_dir = Path(cache_dir)
    fingerprint = extraction_fingerprint()
    extraction_path = cache_dir / "extraction_config.json"
    if extraction_path.exists():
        existing = json.loads(extraction_path.read_text(encoding="utf-8"))
        if existing != fingerprint:
            raise ValueError("Onset cache extraction configuration changed; choose a new cache directory")
    else:
        atomic_json(extraction_path, fingerprint)
    started = time.monotonic()
    status_path = cache_dir / f"status_{normalize_split(split)}.json"
    status = {"status": "running", "split": normalize_split(split), "selected": len(recordings),
              "completed": 0, "cached": 0, "failures": []}
    atomic_json(status_path, status)
    envelopes = []
    try:
        for index, recording in enumerate(recordings):
            curve, cached = audio_envelope(recording, cache_dir, fingerprint)
            envelopes.append(curve)
            status["cached" if cached else "completed"] += 1
            if (index + 1) % 10 == 0 or index == len(recordings) - 1:
                status["elapsed_seconds"] = round(time.monotonic() - started, 3)
                atomic_json(status_path, status)
                print(json.dumps({"event": "onset_cache", "split": split, "processed": index + 1,
                                  "selected": len(recordings), "cached": status["cached"]}), flush=True)
    except Exception as error:
        status["status"] = "failed"
        status["failures"].append({"recording_id": recording["recording_id"], "error": str(error)})
        atomic_json(status_path, status)
        raise
    status.update(status="complete", elapsed_seconds=round(time.monotonic() - started, 3))
    atomic_json(status_path, status)
    return processed, recordings, charts, envelopes, fingerprint, status


def onset_baseline(config, *, split="validation", cache_dir="artifacts/audio/onset-v1", smooth_ms=40.0,
                   balanced_repeats=20, bootstrap_samples=1000, scores_output=None):
    processed, recordings, charts, audio_curves, fingerprint, _ = cache_envelopes(
        config, split=split, cache_dir=cache_dir)
    hop_seconds = FEATURE_CONFIG["hop_samples"] / FEATURE_CONFIG["sample_rate"]
    chart_curves = []
    for chart in charts:
        path = Path(chart["chart_cache_path"])
        if not path.is_absolute():
            path = processed / path
        with np.load(path, allow_pickle=False) as values:
            chart_curves.append(chart_head_envelope(values["notes"], hop_seconds=hop_seconds))
    scores = cosine_scores(audio_curves, chart_curves, smooth_ms=smooth_ms, hop_seconds=hop_seconds)
    aids = [r["recording_id"] for r in recordings]
    cids = [c["recording_id"] for c in charts]
    chart_ids = [c["chart_id"] for c in charts]
    family_ids = [r["split_group_id"] for r in recordings]
    seed = int(config.get("training", {}).get("seed", 20261202))
    result = retrieval_metrics(scores, aids, cids, chart_ids)
    if balanced_repeats:
        result["balanced_gallery"] = balanced_gallery_metrics(scores, aids, cids, repeats=balanced_repeats, seed=seed)
    if bootstrap_samples:
        result["family_bootstrap"] = family_bootstrap(scores, aids, cids, dict(zip(aids, family_ids)),
                                                      samples=bootstrap_samples, seed=seed)
    result.update({"method": "onset_pattern_cosine", "split": normalize_split(split), "smooth_ms": smooth_ms,
                   "fit_split": None, "alignment": "original_audio_relative_ms_no_lag_or_warping",
                   "chart_onsets": "one_count_per_tap_or_hold_start;no_release_counts",
                   "chart_extent": "own_note_heads_and_hold_ends_only",
                   "smoothing": "gaussian_sigma_ms;radius_ceil_4sigma;zero_boundary;nonnegative_tail_retained",
                   "normalization": "independent_full_curve_l2;zero_energy_is_an_error",
                   "extraction": fingerprint,
                   "provenance": {"manifest_sha256": {str((processed / name).resolve()): sha256_file(processed / name)
                                  for name in ["charts.jsonl", "recordings.jsonl", "split_manifest.json"]},
                                  "seed": seed, "no_fitted_parameters": True}})
    if scores_output:
        destination = Path(scores_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, scores=scores, audio_ids=np.array(aids), chart_ids=np.array(chart_ids),
                                chart_recording_ids=np.array(cids), family_ids=np.array(family_ids),
                                metadata=json.dumps({"method": result["method"], "split": result["split"],
                                                     "smooth_ms": smooth_ms, "provenance": result["provenance"]}))
        temporary.replace(destination)
        result["scores_path"] = str(destination.resolve())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="validation")
    parser.add_argument("--cache-dir", default="artifacts/audio/onset-v1")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--smooth-ms", type=float, default=40.0)
    parser.add_argument("--balanced-repeats", type=int, default=20)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--scores-output")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if not math.isfinite(args.smooth_ms) or args.smooth_ms < 0:
        parser.error("--smooth-ms must be finite and nonnegative")
    if args.balanced_repeats < 0 or args.bootstrap_samples < 0:
        parser.error("Repeat/sample counts cannot be negative")
    if not args.cache_only and not args.output:
        parser.error("--output is required when evaluating")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.cache_only:
        result = cache_envelopes(config, split=args.split, cache_dir=args.cache_dir)[-1]
    else:
        result = onset_baseline(config, split=args.split, cache_dir=args.cache_dir, smooth_ms=args.smooth_ms,
                                balanced_repeats=args.balanced_repeats, bootstrap_samples=args.bootstrap_samples,
                                scores_output=args.scores_output)
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
