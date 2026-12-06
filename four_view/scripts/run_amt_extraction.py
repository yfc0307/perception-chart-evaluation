"""Run genuine corpus extraction to completion and audit every requested cache.

Designed to run independently of the desktop turn. No schedules, training, or
test retrieval are launched. Atomic status files expose progress and failures.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "src"))

import numpy as np
from music_chart.audio import sha256_file
from fourview import amt
from fourview.amt import MuScriptorBackend, extract_amt, _records, _matching_cache
from fourview.config import load_config
from fourview import status_io
from fourview.status_io import atomic_json


def audit(config, fingerprint):
    cache = Path(config["data"]["view_cache_dir"])
    records = _records(config, "all", None)
    result = {"recordings": len(records), "complete_pairs": 0, "notes": 0,
              "percussion_events": 0, "zero_duration_events": 0,
              "hidden_frames": 0, "audio_seconds": 0., "failures": [], "splits": {}}
    for record in records:
        rid = record["recording_id"]
        paths = {view: cache / folder / f"{rid}.npz" for view, folder in (("S", "scores"), ("H", "hidden"))}
        available = {view: _matching_cache(path, record, fingerprint) for view, path in paths.items()}
        if not all(available.values()):
            result["failures"].append({"recording_id": rid, "available": available})
            continue
        with np.load(paths["S"], allow_pickle=False) as score, np.load(paths["H"], allow_pickle=False) as hidden:
            duration = float(score["duration"])
            if abs(duration - float(hidden["duration"])) > 1e-8:
                raise ValueError(f"Music views have different complete-audio durations: {rid}")
            if hidden["features"].shape != (math.ceil(duration / fingerprint["pool_seconds"]), 1024):
                raise ValueError(f"Incomplete hidden-feature time coverage: {rid}")
            notes = score["note_events"]
            result["notes"] += len(notes)
            result["percussion_events"] += int(notes[:, 4].sum())
            result["zero_duration_events"] += int((notes[:, 1] == 0).sum())
            result["hidden_frames"] += len(hidden["times"])
            result["audio_seconds"] += duration
        result["complete_pairs"] += 1
        result["splits"][record["split"]] = result["splits"].get(record["split"], 0) + 1
    result["extractor_fingerprint"] = fingerprint
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "extract_amt_local.json"))
    args = parser.parse_args()
    # Persistence-only injection: preserve the pinned numerical adapter and all
    # existing cache fingerprints while tolerating concurrent Windows readers.
    amt.atomic_json = atomic_json
    config = load_config(args.config)
    status_path = ROOT / "artifacts" / "amt_job.json"
    status = {"status": "loading", "pid": os.getpid(), "parent_pid": os.getppid(),
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "config": str(Path(args.config).resolve()), "config_sha256": sha256_file(args.config),
              "script_sha256": sha256_file(__file__), "views": ["S", "H"],
              "status_io_sha256": sha256_file(status_io.__file__),
              "requested_recordings": len(_records(config, "all", None))}
    atomic_json(status_path, status)
    started = time.monotonic()
    try:
        backend = MuScriptorBackend(config)
        model = backend.transcriber._model
        atomic_json(ROOT / "artifacts" / "local_weights_verification.json", {
            "loaded": True, "pinned_file_hashes_verified": True,
            "parameters": sum(p.numel() for p in model.parameters()),
            "all_frozen": all(not p.requires_grad for p in model.parameters()),
            "device": str(next(model.parameters()).device), "load_seconds": time.monotonic() - started,
            "fingerprint": backend.fingerprint,
        })
        status.update(status="running", fingerprint=backend.fingerprint)
        atomic_json(status_path, status)
        report = extract_amt(config, split="all", views=("S", "H"), backend=backend)
        status.update(status="auditing", extraction_report=report)
        atomic_json(status_path, status)
        result = audit(config, backend.fingerprint)
        atomic_json(ROOT / "artifacts" / "amt_full_audit.json", result)
        status.update(status="complete" if result["complete_pairs"] == result["recordings"] else "complete_with_failures",
                      complete_pairs=result["complete_pairs"], failed_pairs=len(result["failures"]),
                      elapsed_seconds=time.monotonic() - started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(status_path, status)
        print(json.dumps(status, indent=2), flush=True)
    except BaseException as error:
        status.update(status="failed", error_type=type(error).__name__, error=str(error)[:2000],
                      elapsed_seconds=time.monotonic() - started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(status_path, status)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
