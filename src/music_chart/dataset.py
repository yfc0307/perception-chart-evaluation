"""Recording-first whole-song examples. No metadata enters model features."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_split(split):
    return "validation" if split == "val" else split


@lru_cache(maxsize=128)
def _load_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


class PairDataset(Dataset):
    def __init__(self, processed_dir, audio_cache_dir, split, recording_ids=None, seed=20261202):
        self.processed_dir = Path(processed_dir)
        self.audio_cache_dir = Path(audio_cache_dir)
        split = normalize_split(split)
        self.split, self.seed, self.epoch = split, int(seed), 0
        selected = None if recording_ids is None else set(recording_ids)
        all_records = read_jsonl(self.processed_dir / "recordings.jsonl")
        self.recordings = [r for r in all_records if (split == "all" or normalize_split(r["split"]) == split)
                           and (selected is None or r["recording_id"] in selected)]
        self.recordings.sort(key=lambda r: r["recording_id"])
        self._records = {r["recording_id"]: r for r in self.recordings}
        self.charts = [c for c in read_jsonl(self.processed_dir / "charts.jsonl") if c["recording_id"] in self._records]
        self.charts.sort(key=lambda c: c["chart_id"])
        self._charts = {c["chart_id"]: c for c in self.charts}
        self.by_recording = {rid: [] for rid in self._records}
        for c in self.charts:
            self.by_recording[c["recording_id"]].append(c["chart_id"])
        if not self.recordings:
            raise ValueError(f"No recordings for split={split!r}")
        if selected is not None and selected != set(self._records):
            raise ValueError("Requested recording IDs are not all in the requested split")
        missing = [rid for rid in self._records if not (self.audio_cache_dir / f"{rid}.npz").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} audio caches (first: {missing[0]}). Run music-chart cache-audio; examples are never silently omitted.")
        for rid, chart_ids in self.by_recording.items():
            if not chart_ids:
                raise ValueError(f"Recording has no charts: {rid}")
        self._variant_order = {}
        for rid, ids in self.by_recording.items():
            digest = hashlib.sha256(f"{self.seed}:{rid}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            self._variant_order[rid] = list(rng.permutation(ids))

    def __len__(self):
        return len(self.recordings)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        return self.load_pair(self.recordings[index]["recording_id"])

    def load_pair(self, recording_id, chart_id=None):
        record = self._records[recording_id]
        variants = self._variant_order[recording_id]
        chart_id = chart_id or variants[self.epoch % len(variants)]
        chart = self._charts[chart_id]
        if chart["recording_id"] != recording_id:
            raise ValueError("Chart and audio are not a positive pair")
        cache = _load_npz(str(self.audio_cache_dir / f"{recording_id}.npz"))
        path = Path(chart["chart_cache_path"])
        if not path.is_absolute():
            path = self.processed_dir / path
        if "metadata" in cache:
            meta = json.loads(str(cache["metadata"].item()))
            if meta.get("audio_sha256") != record["audio_sha256"]:
                raise ValueError(f"Stale audio cache for {recording_id}")
        features = cache["features"]
        times = cache["times"]
        if features.ndim != 2 or times.shape != (features.shape[0],) or not len(times):
            raise ValueError(f"Invalid audio cache for {recording_id}")
        return {
            "recording_id": recording_id, "chart_id": chart_id,
            "split_group_id": record["split_group_id"],
            "audio_features": features, "audio_times": times,
            "chart": _load_npz(str(path)),
        }

