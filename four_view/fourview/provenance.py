"""Checkpoint fingerprints include the original code and the derived views used."""
from pathlib import Path
from music_chart.train import _environment, _hash_file


def environment(config, datasets=()):
    result = _environment(config)
    root = Path(__file__).resolve().parents[1]
    files = list((root / "fourview").glob("*.py"))
    files.extend((root.parent / "src" / "music_chart").glob("*.py"))
    cache = Path(config["data"]["view_cache_dir"])
    files.extend(p for p in cache.glob("*.json") if "audit" not in p.name and "progress" not in p.name)
    files.extend(cache.glob("*/extraction_config.json"))
    views = set(config["model"].get("views", ["A", "C", "S", "V"]))
    fingerprints = {}
    seen = set()
    for dataset in datasets:
        for view, fingerprint in dataset.view_fingerprints.items():
            if view in fingerprints and fingerprints[view] != fingerprint:
                raise ValueError(f"Training and validation use different {view} extractors")
            fingerprints[view] = fingerprint
        if "V" in views:
            fingerprints["V"] = dataset.render_fingerprint
        for recording in dataset.recordings:
            rid = recording["recording_id"]
            if rid in seen:
                continue
            seen.add(rid)
            for view, folder in (("S", "scores"), ("H", "hidden")):
                if view in views:
                    files.append(cache / folder / f"{rid}.npz")
    # Missing is also a state: filling a view after training must not silently
    # change the training/resume experiment or a reported missing-view setting.
    result["fourview_input_sha256"] = {
        str(p.resolve()): _hash_file(p) if p.is_file() else None
        for p in sorted(set(files), key=str)
    }
    result["framework"] = "fourview_v1"
    result["view_fingerprints"] = fingerprints
    return result


def verify_checkpoint_inputs(saved):
    for group in ("manifest_sha256", "fourview_input_sha256"):
        for filename, expected in saved.get(group, {}).items():
            path = Path(filename)
            actual = _hash_file(path) if path.is_file() else None
            if actual != expected:
                raise ValueError(f"Checkpoint input changed: {filename}")


def verify_dataset_views(dataset, saved):
    actual = dict(dataset.view_fingerprints)
    if "V" in dataset.views:
        actual["V"] = dataset.render_fingerprint
    if actual != saved.get("view_fingerprints", {}):
        raise ValueError("Evaluation derived-view extractors differ from training")
