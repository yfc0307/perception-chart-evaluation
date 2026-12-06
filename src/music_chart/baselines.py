"""A duration-only retrieval control, fitted on training recordings only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .dataset import read_jsonl, normalize_split
from .evaluate import retrieval_metrics, balanced_gallery_metrics


def chart_duration(chart, processed_dir):
    path = Path(chart["chart_cache_path"])
    if not path.is_absolute():
        path = Path(processed_dir) / path
    with np.load(path, allow_pickle=False) as value:
        bounds = value["bar_bounds_ms"]
        return float((bounds[-1, 1] - bounds[0, 0]) / 1000)


def duration_baseline(config, split="validation"):
    processed = Path(config["data"]["processed_dir"])
    recordings = read_jsonl(processed / "recordings.jsonl")
    charts = read_jsonl(processed / "charts.jsonl")
    records = {r["recording_id"]: r for r in recordings}
    durations = {c["chart_id"]: chart_duration(c, processed) for c in charts}
    training = [c for c in charts if c["split"] == "train"]
    counts = {}
    for chart in training:
        counts[chart["recording_id"]] = counts.get(chart["recording_id"], 0) + 1
    x = np.array([[1.0, np.log(durations[c["chart_id"]])] for c in training])
    y = np.array([np.log(records[c["recording_id"]]["duration_seconds"]) for c in training])
    weights = np.array([1 / np.sqrt(counts[c["recording_id"]]) for c in training])
    coefficients = np.linalg.lstsq(x * weights[:, None], y * weights, rcond=None)[0]
    gallery_audio = sorted([r for r in recordings if normalize_split(r["split"]) == normalize_split(split)], key=lambda r: r["recording_id"])
    gallery_charts = sorted([c for c in charts if normalize_split(c["split"]) == normalize_split(split)], key=lambda c: c["chart_id"])
    audio_log_duration = np.log([r["duration_seconds"] for r in gallery_audio])
    predicted = coefficients[0] + coefficients[1] * np.log([durations[c["chart_id"]] for c in gallery_charts])
    scores = -np.abs(audio_log_duration[:, None] - predicted[None, :])
    aids = [r["recording_id"] for r in gallery_audio]
    cids = [c["recording_id"] for c in gallery_charts]
    result = retrieval_metrics(scores, aids, cids, [c["chart_id"] for c in gallery_charts])
    result.update({"method": "training_fitted_log_duration_only", "split": split,
                   "coefficients_intercept_slope": coefficients.tolist(), "fit_split": "train",
                   "fit_weighting": "equal_recording_weight", "no_audio_or_chart_neural_features": True,
                   "balanced_gallery": balanced_gallery_metrics(scores, aids, cids, repeats=20, seed=20261202)})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    result = duration_baseline(config, args.split)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"method": result["method"], "split": args.split, "selection_score": result["selection_score"], "audio_to_chart": result["audio_to_chart"], "chart_to_audio": result["chart_to_audio"]}))


if __name__ == "__main__":
    main()
