"""Four-view datasets that reuse the original immutable family split and caches."""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from music_chart.audio import atomic_json
from music_chart.batching import collate_pairs
from music_chart.dataset import PairDataset, normalize_split, read_jsonl
from .render import RenderConfig, chart_content_fingerprint, render_chart, renderer_fingerprint


def render_config(config: dict) -> RenderConfig:
    values = config.get("render", {})
    return RenderConfig(height=int(values.get("height", 256)), width=int(values.get("width", 64)))


def _read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as cached:
        return {key: cached[key] for key in cached.files}


def _metadata(cached: dict, path: Path) -> dict:
    if "metadata" not in cached:
        raise ValueError(f"Missing cache provenance: {path}")
    result = json.loads(str(cached["metadata"].item()))
    if not isinstance(result, dict):
        raise ValueError(f"Invalid cache metadata: {path}")
    return result


def _read_metadata(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as cached:
        return _metadata(cached, path)


def _fingerprint(metadata: dict, path: Path):
    value = metadata.get("extractor_fingerprint")
    if value is None:
        raise ValueError(f"Missing extractor fingerprint: {path}")
    return value


def _duration(cached: dict, path: Path) -> float:
    key = "duration" if "duration" in cached else "duration_seconds"
    if key not in cached:
        raise ValueError(f"Missing whole-audio duration: {path}")
    value = float(cached[key].item())
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid whole-audio duration: {path}")
    return value


class FourViewDataset(PairDataset):
    """Add derived views without changing which recordings or charts are retained.

    A missing cache file is an unfinished extraction by default and raises. An
    explicit ``status=failed`` cache is a known unavailable view and is retained.
    ``allow_missing_views`` is only an explicit engineering/ablation override.
    Successful empty transcriptions remain valid symbolic views of a silent song.
    """
    def __init__(self, config, split, recording_ids=None, seed=None):
        self.config = config
        self.views = tuple(config.get("model", {}).get("views", ["A", "C", "V", "S"]))
        self.view_cache_dir = Path(config["data"]["view_cache_dir"])
        self.allow_missing = bool(config["data"].get("allow_missing_views", False))
        self.render_config = render_config(config)
        self.render_fingerprint = renderer_fingerprint(self.render_config)
        self.score_window_seconds = float(config.get("model", {}).get("score_window_seconds", 5.0))
        if not math.isfinite(self.score_window_seconds) or self.score_window_seconds <= 0:
            raise ValueError("score_window_seconds must be positive")
        self.view_fingerprints = {}
        super().__init__(config["data"]["processed_dir"], config["data"]["audio_cache_dir"], split,
                         recording_ids=recording_ids,
                         seed=config.get("training", {}).get("seed", 20261202) if seed is None else seed)
        for view, folder in (("S", "scores"), ("H", "hidden")):
            if view not in self.views:
                continue
            expected = config["data"].get("score_extractor_fingerprint" if view == "S" else "hidden_extractor_fingerprint")
            for extraction_path in (self.view_cache_dir / "amt_extraction.json",
                                    self.view_cache_dir / folder / "extraction_config.json"):
                if extraction_path.is_file():
                    manifest = json.loads(extraction_path.read_text(encoding="utf-8"))
                    declared = manifest.get("extractor_fingerprint", manifest.get("fingerprint"))
                    if declared is not None:
                        if expected is not None and expected != declared:
                            raise ValueError(f"Configured {view} fingerprint differs from extraction manifest")
                        expected = declared
            missing = []
            for record in self.recordings:
                path = self.view_cache_dir / folder / f"{record['recording_id']}.npz"
                if not path.is_file():
                    missing.append(record["recording_id"])
                    continue
                metadata = _read_metadata(path)
                self._validate_identity(metadata, record, path)
                fingerprint = _fingerprint(metadata, path)
                if expected is None:
                    expected = fingerprint
                elif fingerprint != expected:
                    raise ValueError(f"Mixed or stale {view} extractor fingerprints: {path}")
            self.view_fingerprints[view] = expected
            if missing and not self.allow_missing:
                raise FileNotFoundError(f"Missing {len(missing)} {folder} caches; first {missing[0]}. Extract views or explicitly set data.allow_missing_views for an engineering check; recordings are never dropped.")

    @staticmethod
    def _validate_identity(metadata, record, path):
        if metadata.get("audio_sha256") != record["audio_sha256"]:
            raise ValueError(f"Stale audio identity in derived cache: {path}")
        if metadata.get("status") not in ("ok", "failed"):
            raise ValueError(f"Unknown derived-cache status: {path}")

    def _derived(self, recording_id: str, view: str):
        folder = "scores" if view == "S" else "hidden"
        path = self.view_cache_dir / folder / f"{recording_id}.npz"
        if not path.is_file():
            if self.allow_missing:
                return None
            raise FileNotFoundError(path)
        cached = _read_npz(path)
        metadata = _metadata(cached, path)
        self._validate_identity(metadata, self._records[recording_id], path)
        if _fingerprint(metadata, path) != self.view_fingerprints[view]:
            raise ValueError(f"Derived cache changed after dataset initialization: {path}")
        return None if metadata["status"] == "failed" else (cached, path)

    @lru_cache(maxsize=8)
    def _images(self, chart_id):
        chart = self._charts[chart_id]
        source = Path(chart["chart_cache_path"])
        if not source.is_absolute():
            source = self.processed_dir / source
        arrays = _read_npz(source)
        path = self.view_cache_dir / "visual" / f"{chart_id}.npz"
        if path.is_file():
            cached = _read_npz(path)
            metadata = _metadata(cached, path)
            if metadata.get("renderer") != self.render_fingerprint or metadata.get("chart_content_sha256") != chart_content_fingerprint(arrays):
                raise ValueError(f"Stale rendered-chart cache: {path}")
            images = cached["images"]
            expected = (len(arrays["bar_hold"]), 3, self.render_config.height, self.render_config.width)
            if images.shape != expected or images.dtype != np.uint8:
                raise ValueError(f"Invalid rendered-chart cache shape/dtype: {path}")
            if metadata.get("images_sha256") != hashlib.sha256(images.tobytes()).hexdigest():
                raise ValueError(f"Rendered pixels fail their checksum: {path}")
            return images
        # Rendering is deterministic and cheap; no disk mutation during training.
        return render_chart(arrays, self.render_config)[0]

    def load_pair(self, recording_id, chart_id=None):
        result = super().load_pair(recording_id, chart_id)
        if "V" in self.views:
            result["bar_images"] = self._images(result["chart_id"])
        if "S" in self.views:
            value = self._derived(recording_id, "S")
            result.update(score_available=value is not None, score_duration=0.0,
                          score_events=np.empty((0, 5), dtype=np.float32),
                          score_window_seconds=self.score_window_seconds)
            if value is not None:
                cached, path = value
                events = np.asarray(cached["note_events"], dtype=np.float32)
                duration = _duration(cached, path)
                if events.ndim != 2 or events.shape[1] != 5 or not np.isfinite(events).all():
                    raise ValueError(f"Invalid note-event matrix: {path}")
                if len(events):
                    if np.any(events[:, 0] < 0) or np.any(events[:, 0] >= duration) or np.any(np.diff(events[:, 0]) < 0):
                        raise ValueError(f"Note onsets must be chronological and inside the full recording: {path}")
                    # Preserve raw instantaneous estimates (including retriggers
                    # and percussion imports); only negative durations are invalid.
                    if np.any(events[:, 1] < 0) or np.any(events[:, 0] + events[:, 1] > duration + 0.002):
                        raise ValueError(f"Invalid transcribed note durations: {path}")
                    if np.any(events[:, 2] < 0) or np.any(events[:, 2] > 127) or np.any(events[:, 3] < 0) or np.any(events[:, 3] > 128):
                        raise ValueError(f"Invalid pitch/program: {path}")
                    if not np.isin(events[:, 4], [0, 1]).all():
                        raise ValueError(f"Invalid drum flags: {path}")
                result.update(score_events=events, score_duration=duration)
        if "H" in self.views:
            value = self._derived(recording_id, "H")
            dim = int(self.config.get("model", {}).get("hidden_feature_dim", 1024))
            result.update(hidden_available=value is not None,
                          hidden_features=np.empty((0, dim), dtype=np.float32),
                          hidden_times=np.empty(0, dtype=np.float32))
            if value is not None:
                cached, path = value
                features = np.asarray(cached["features"], dtype=np.float32)
                times = np.asarray(cached["times"], dtype=np.float32)
                duration = _duration(cached, path)
                if features.ndim != 2 or features.shape[1] != dim or not len(features) or times.shape != (len(features),):
                    raise ValueError(f"Invalid hidden-feature cache shape: {path}")
                if not np.isfinite(features).all() or not np.isfinite(times).all() or np.any(times < 0) or np.any(times > duration) or np.any(np.diff(times) < 0):
                    raise ValueError(f"Invalid hidden-feature values or timestamps: {path}")
                result.update(hidden_features=features, hidden_times=times)
        return result


def _pad(sequence, trailing_shape=()):
    # Empty successful transcriptions still need a physical padded slot. Its
    # validity is false, and the score encoder supplies a valid window CLS.
    lengths = torch.tensor([len(item) for item in sequence], dtype=torch.long)
    if int(lengths.max()) == 0:
        values = torch.zeros((len(sequence), 1, *trailing_shape), dtype=torch.float32)
    else:
        values = pad_sequence(sequence, batch_first=True)
    mask = torch.arange(values.shape[1])[None, :] < lengths[:, None]
    return values, mask


def collate_fourview(samples):
    result = collate_pairs(samples)
    if any("bar_images" in sample for sample in samples):
        if not all("bar_images" in sample for sample in samples):
            raise ValueError("Visual view must be supplied consistently within a batch")
        for sample in samples:
            if len(sample["bar_images"]) != len(sample["chart"]["bar_hold"]):
                raise ValueError("Images do not cover every chart bar")
        result["bar_images"] = torch.from_numpy(np.concatenate([sample["bar_images"] for sample in samples])).float().div_(255)
    if any("score_events" in sample for sample in samples):
        features, times = [], []
        for sample in samples:
            events = np.array(sample["score_events"], dtype=np.float32, copy=True)
            times.append(torch.from_numpy(events[:, 0].copy()))
            if len(events):
                window = float(sample.get("score_window_seconds", 5.0))
                events[:, 0] = np.remainder(events[:, 0], window) / window
                events[:, 2] /= 127.0
                events[:, 3] /= 128.0
            features.append(torch.from_numpy(events))
        result["score_features"], result["score_mask"] = _pad(features, (5,))
        result["score_times"], _ = _pad(times)
        result["score_durations"] = torch.tensor([s["score_duration"] for s in samples], dtype=torch.float32)
        result["score_available"] = torch.tensor([s["score_available"] for s in samples], dtype=torch.bool)
    if any("hidden_features" in sample for sample in samples):
        features = [torch.as_tensor(s["hidden_features"], dtype=torch.float32) for s in samples]
        times = [torch.as_tensor(s["hidden_times"], dtype=torch.float32) for s in samples]
        result["hidden_features"], result["hidden_mask"] = _pad(features, (features[0].shape[1],))
        result["hidden_times"], _ = _pad(times)
        result["hidden_available"] = torch.tensor([s["hidden_available"] for s in samples], dtype=torch.bool)
    return result


def prepare_visuals(config, split="all", limit=None):
    """Create reproducible derived images without rewriting charts or splits.

    ``limit`` counts charts, not recordings. Existing matching caches are checked
    and retained; stale caches raise instead of being silently replaced.
    """
    processed = Path(config["data"]["processed_dir"])
    destination = Path(config["data"]["view_cache_dir"]) / "visual"
    destination.mkdir(parents=True, exist_ok=True)
    render = render_config(config)
    fingerprint = renderer_fingerprint(render)
    charts = sorted(read_jsonl(processed / "charts.jsonl"), key=lambda row: row["chart_id"])
    split = normalize_split(split)
    charts = [row for row in charts if split == "all" or normalize_split(row["split"]) == split]
    if limit is not None:
        if int(limit) < 1:
            raise ValueError("limit must be positive")
        charts = charts[:int(limit)]
    if not charts:
        raise ValueError("No charts selected for visual preparation")
    manifest = destination / "extraction_config.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != fingerprint:
        raise ValueError("Visual renderer/settings differ from the existing cache; use a separate view_cache_dir")
    atomic_json(manifest, fingerprint)
    total = {"charts": 0, "bars": 0, "event_rows": 0, "lane_actions": 0,
             "same_action_pixel_collisions": 0, "onset_pixel_collisions": 0,
             "created": 0, "reused": 0, "split": split, "limit": limit}
    for row in charts:
        source = Path(row["chart_cache_path"])
        if not source.is_absolute():
            source = processed / source
        arrays = _read_npz(source)
        content_hash = chart_content_fingerprint(arrays)
        path = destination / f"{row['chart_id']}.npz"
        if path.exists():
            cached = _read_npz(path)
            metadata = _metadata(cached, path)
            if metadata.get("renderer") != fingerprint or metadata.get("chart_content_sha256") != content_hash:
                raise ValueError(f"Stale visual cache: {path}")
            if cached["images"].shape != (len(arrays["bar_hold"]), 3, render.height, render.width) or cached["images"].dtype != np.uint8:
                raise ValueError(f"Invalid rendered images: {path}")
            if metadata.get("images_sha256") != hashlib.sha256(cached["images"].tobytes()).hexdigest():
                raise ValueError(f"Rendered pixels fail their checksum: {path}")
            audit = metadata["audit"]
            total["reused"] += 1
        else:
            images, audit = render_chart(arrays, render)
            metadata = {"chart_id": row["chart_id"], "chart_content_sha256": content_hash,
                        "renderer": fingerprint, "audit": audit,
                        "images_sha256": hashlib.sha256(images.tobytes()).hexdigest()}
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, images=images, metadata=np.array(json.dumps(metadata, sort_keys=True)))
            temporary.replace(path)
            total["created"] += 1
        total["charts"] += 1
        for key in ("bars", "event_rows", "lane_actions", "same_action_pixel_collisions", "onset_pixel_collisions"):
            total[key] += int(audit[key])
    total["renderer"] = fingerprint
    atomic_json(destination / f"audit_{split}_{'all' if limit is None else limit}.json", total)
    return total
