"""Portable paths and validation for the isolated experiment."""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    # Paths in all supplied configs are relative to four_view/, not the shell.
    base = path.parent.parent if path.parent.name == "configs" else path.parent
    config = copy.deepcopy(config)
    for key in ("processed_dir", "audio_cache_dir", "view_cache_dir"):
        value = Path(config["data"][key])
        config["data"][key] = str((base / value).resolve() if not value.is_absolute() else value.resolve())
    for key in ("run_dir",):
        value = Path(config[key])
        config[key] = str((base / value).resolve() if not value.is_absolute() else value.resolve())
    for key in ("cache_dir", "source_dir", "checkpoint_dir", "weights_path"):
        if key in config.get("amt", {}):
            value = Path(config["amt"][key])
            config["amt"][key] = str((base / value).resolve() if not value.is_absolute() else value.resolve())
    validate_config(config)
    return config


def validate_config(config):
    views = config["model"].get("views", ["A", "C", "V", "S"])
    if len(set(views)) != len(views) or not set(views) <= {"A", "S", "H", "C", "V"}:
        raise ValueError("views must be distinct members of A,S,H,C,V")
    if not set(views) & {"A", "S", "H"} or not set(views) & {"C", "V"}:
        raise ValueError("At least one music view and one chart view are required")
    data = config["data"]
    for output in (Path(data["view_cache_dir"]).resolve(), Path(config["run_dir"]).resolve()):
        for original in (Path(data["processed_dir"]).resolve(), Path(data["audio_cache_dir"]).resolve()):
            if output == original or output in original.parents or original in output.parents:
                raise ValueError("New outputs must be separate from the original data caches")
    evaluation = config.get("evaluation", {})
    primary = evaluation.get("selection_pair", "A-C")
    if primary != "fused":
        pair = primary.split("-")
        if len(pair) != 2 or pair[0] not in set(views) & {"A", "S", "H"} or pair[1] not in set(views) & {"C", "V"}:
            raise ValueError("selection_pair must be an enabled music-chart pair or fused")
    if float(config.get("training", {}).get("structure_weight", 0)) < 0:
        raise ValueError("structure_weight must be nonnegative")
    if config.get("training", {}).get("structure_weight", 0) and not {"C", "V"} <= set(views):
        raise ValueError("Local chart structure loss requires both C and V")
    return config
