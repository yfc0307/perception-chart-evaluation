"""Frozen MERT extraction over full recordings; resumable, fingerprinted caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

CACHE_SCHEMA = 1


def remap_weight_norm(state, expected_keys):
    """MERT's published legacy weight_norm names changed in newer PyTorch."""
    result = {}
    for key, value in state.items():
        target = key
        if key.endswith(".weight_g"):
            alternative = key[:-len("weight_g")] + "parametrizations.weight.original0"
            if alternative in expected_keys:
                target = alternative
        elif key.endswith(".weight_v"):
            alternative = key[:-len("weight_v")] + "parametrizations.weight.original1"
            if alternative in expected_keys:
                target = alternative
        if target in result:
            raise ValueError(f"Duplicate checkpoint key after weight-norm migration: {target}")
        result[target] = value
    return result


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def decode_audio(path, sample_rate=24000):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg must be on PATH for audio decoding")
    result = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
                             "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"],
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    waveform = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Empty or nonfinite decoded audio")
    return waveform


def split_windows(waveform, window_samples, minimum_samples=400):
    """All samples exactly once; merge a sub-receptive-field tail into last window."""
    starts = list(range(0, len(waveform), window_samples))
    if len(starts) > 1 and len(waveform) - starts[-1] < minimum_samples:
        starts.pop()
    if len(waveform) < minimum_samples:
        raise ValueError("Audio shorter than the feature extractor receptive field")
    return [(start, waveform[start:end]) for start, end in zip(starts, starts[1:] + [len(waveform)])]


def pool_frames(features, times, duration, pool_seconds=0.25):
    """Time-bin pooling with explicit handling of tiny final bins and no padding."""
    n = max(1, int(math.ceil(duration / pool_seconds)))
    indices = np.minimum((times / pool_seconds).astype(np.int64), n - 1)
    sums = np.zeros((n, features.shape[1]), dtype=np.float32)
    count = np.zeros(n, dtype=np.int64)
    np.add.at(sums, indices, features.astype(np.float32))
    np.add.at(count, indices, 1)
    centers = (np.arange(n) * pool_seconds + np.minimum((np.arange(n) + 1) * pool_seconds, duration)) / 2
    for index in np.flatnonzero(count == 0):
        nearest = int(np.argmin(np.abs(times - centers[index])))
        sums[index] = features[nearest]
        count[index] = 1
    return sums / count[:, None].astype(np.float32), centers.astype(np.float32)


class MERTExtractor:
    def __init__(self, config):
        cache_dir = Path(config["cache_dir"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HF_MODULES_CACHE"] = str(cache_dir / "modules")
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        from huggingface_hub import HfApi, snapshot_download
        import torch
        from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor
        import transformers

        self.config = dict(config)
        lock_path = cache_dir / "mert_revision.json"
        requested = config.get("revision", "main")
        if lock_path.exists():
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            if lock["model_id"] != config["model_id"]:
                raise ValueError("Model ID differs from pinned cache revision")
            if requested not in ("main", lock["revision"]):
                raise ValueError("Requested revision differs from existing cache lock")
            revision = lock["revision"]
        else:
            info = HfApi().model_info(config["model_id"], revision=requested)
            revision = info.sha
            atomic_json(lock_path, {"model_id": config["model_id"], "revision": revision})
        download_args = dict(repo_id=config["model_id"], revision=revision, cache_dir=str(cache_dir / "hub"),
            allow_patterns=["config.json", "preprocessor_config.json", "modeling_MERT.py", "configuration_MERT.py", "model.safetensors", "pytorch_model.bin"])
        try:
            snapshot = snapshot_download(**download_args, local_files_only=True)
            required = ["config.json", "preprocessor_config.json", "modeling_MERT.py", "configuration_MERT.py"]
            if not all((Path(snapshot) / f).is_file() for f in required) or not any((Path(snapshot) / f).is_file() for f in ("model.safetensors", "pytorch_model.bin")):
                raise FileNotFoundError("Incomplete local model snapshot")
        except (FileNotFoundError, OSError):
            snapshot = snapshot_download(**download_args)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(snapshot)
        model_config = AutoConfig.from_pretrained(snapshot, trust_remote_code=True)
        self.model = AutoModel.from_config(model_config, trust_remote_code=True)
        safetensor_path = Path(snapshot) / "model.safetensors"
        if safetensor_path.exists():
            from safetensors.torch import load_file
            checkpoint_path = safetensor_path
            state = load_file(str(checkpoint_path), device="cpu")
        else:
            checkpoint_path = Path(snapshot) / "pytorch_model.bin"
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        # Refuse partial initialization: a random positional convolution would
        # invalidate both reproducibility and the claim to use frozen MERT.
        state = remap_weight_norm(state, set(self.model.state_dict()))
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.eval()
        self.model.requires_grad_(False)
        self.device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; explicitly select CPU if desired")
        self.model.to(self.device)
        self.sample_rate = int(self.processor.sampling_rate)
        if self.sample_rate != int(config["sample_rate"]):
            raise ValueError("Requested sample rate does not match MERT processor")
        self.receptive_field, self.stride = 1, 1
        for k, s in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            self.receptive_field += (k - 1) * self.stride
            self.stride *= s
        self.fingerprint = {
            "schema": CACHE_SCHEMA, "model_id": config["model_id"], "revision": revision,
            "sample_rate": self.sample_rate, "window_seconds": config["window_seconds"],
            "pool_seconds": config["pool_seconds"], "layer": "last_hidden_state",
            "processor_normalization": bool(self.processor.do_normalize),
            "frame_stride_samples": self.stride, "frame_receptive_field_samples": self.receptive_field,
            "tail_policy": "unpadded_separate;merge_subreceptive_tail", "feature_dim": self.model.config.hidden_size,
            "model_code_sha256": sha256_file(Path(snapshot) / "modeling_MERT.py"),
            "weights_sha256": sha256_file(checkpoint_path), "weight_loading": "strict_legacy_weight_norm_migration_v1",
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "inference_precision": "bf16" if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32",
            "decoder_version": subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0],
        }

    def extract(self, audio_path):
        import torch
        waveform = decode_audio(audio_path, self.sample_rate)
        windows = split_windows(waveform, round(self.config["window_seconds"] * self.sample_rate), self.receptive_field)
        features, timestamps = [], []
        batch_size = int(self.config.get("window_batch_size", 16))
        index = 0
        # Equal-length batches make convolution/groupnorm independent of zero padding.
        while index < len(windows):
            group = [windows[index]]
            while index + len(group) < len(windows) and len(group) < batch_size:
                candidate = windows[index + len(group)]
                if len(candidate[1]) != len(group[0][1]):
                    break
                group.append(candidate)
            inputs = self.processor([w for _, w in group], sampling_rate=self.sample_rate,
                                    return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                hidden = self.model(**inputs).last_hidden_state.float().cpu().numpy()
            for j, (start, _) in enumerate(group):
                centers = (start + (self.receptive_field - 1) / 2 + np.arange(hidden.shape[1]) * self.stride) / self.sample_rate
                features.append(hidden[j])
                timestamps.append(centers)
            index += len(group)
        duration = len(waveform) / self.sample_rate
        pooled, times = pool_frames(np.concatenate(features), np.concatenate(timestamps), duration, self.config["pool_seconds"])
        return pooled.astype(np.float16), times, duration


def cache_audio(config, limit=None, split=None, recording_ids=None):
    processed = Path(config["data"]["processed_dir"])
    output = Path(config["data"]["audio_cache_dir"])
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (processed / "recordings.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if split:
        rows = [r for r in rows if ("validation" if r["split"] == "val" else r["split"]) == split]
    if recording_ids is not None:
        wanted = set(recording_ids)
        rows = [r for r in rows if r["recording_id"] in wanted]
    rows.sort(key=lambda r: r["recording_id"])
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No recordings selected")
    extractor = MERTExtractor(config["audio"])
    fingerprint_path = output / "extraction_config.json"
    if fingerprint_path.exists() and json.loads(fingerprint_path.read_text(encoding="utf-8")) != extractor.fingerprint:
        raise ValueError("Cache settings changed: use a new audio_cache_dir")
    atomic_json(fingerprint_path, extractor.fingerprint)
    started = time.monotonic()
    status = {"selected": len(rows), "completed": 0, "cached": 0, "failures": [], "status": "running"}
    for index, record in enumerate(rows):
        target = output / (record["recording_id"] + ".npz")
        expected = {**extractor.fingerprint, "recording_id": record["recording_id"], "audio_sha256": record["audio_sha256"]}
        try:
            reusable = False
            if target.exists():
                with np.load(target, allow_pickle=False) as cached:
                    meta = json.loads(str(cached["metadata"].item()))
                    reusable = all(meta.get(k) == v for k, v in expected.items())
                    f, t = cached["features"], cached["times"]
                    reusable = reusable and t.ndim == 1 and len(t) > 0 and f.shape == (len(t), expected["feature_dim"])
                    reusable = reusable and np.isfinite(f).all() and np.isfinite(t).all() and (np.diff(t) > 0).all()
                if not reusable:
                    raise ValueError("Existing cache has a different source or configuration")
            if reusable:
                status["cached"] += 1
            else:
                if sha256_file(record["audio_path"]) != record["audio_sha256"]:
                    raise ValueError("Source audio changed since preprocessing")
                features, times, duration = extractor.extract(record["audio_path"])
                if not np.isfinite(features).all():
                    raise ValueError("Nonfinite extracted features")
                meta = {**expected, "decoded_duration_seconds": duration, "token_count": len(times)}
                temporary = target.with_suffix(".npz.tmp")
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, features=features, times=times, metadata=np.array(json.dumps(meta)))
                temporary.replace(target)
                status["completed"] += 1
        except Exception as error:
            status["failures"].append({"recording_id": record["recording_id"], "error": f"{type(error).__name__}: {error}"})
        status["processed"] = index + 1
        status["elapsed_seconds"] = round(time.monotonic() - started, 2)
        atomic_json(output / "status.json", status)
        print(json.dumps({"audio_cache": f"{index + 1}/{len(rows)}", "new": status["completed"], "reused": status["cached"], "failures": len(status["failures"]), "elapsed_s": status["elapsed_seconds"]}), flush=True)
    status["status"] = "complete" if not status["failures"] else "failed"
    atomic_json(output / "status.json", status)
    if status["failures"]:
        raise RuntimeError(f"{len(status['failures'])} extraction failures; inspect {output / 'status.json'}")
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--recording-ids", nargs="+")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cache_audio(config, args.limit, args.split, args.recording_ids)


if __name__ == "__main__":
    main()
