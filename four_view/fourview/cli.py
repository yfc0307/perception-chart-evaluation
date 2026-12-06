"""Commands for the isolated four-view experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ROOT, load_config


def inspect(config):
    from music_chart.dataset import read_jsonl, normalize_split
    processed = Path(config["data"]["processed_dir"])
    records = read_jsonl(processed / "recordings.jsonl")
    charts = read_jsonl(processed / "charts.jsonl")
    counts = {}
    for split in ("train", "validation", "test"):
        selected = [r for r in records if normalize_split(r["split"]) == split]
        ids = {r["recording_id"] for r in selected}
        counts[split] = {"recordings": len(ids), "families": len({r["split_group_id"] for r in selected}),
                         "charts": sum(c["recording_id"] in ids for c in charts)}
    cache = Path(config["data"]["view_cache_dir"])
    derived = {}
    for view, folder in (("S", "scores"), ("H", "hidden")):
        successful = failed = 0
        import numpy as np
        for r in records:
            path = cache / folder / f"{r['recording_id']}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as arrays:
                    status = json.loads(str(arrays["metadata"].item())).get("status")
                successful += status == "ok"
                failed += status == "failed"
        derived[view] = {"successful": successful, "failed": failed,
                         "missing": len(records) - successful - failed}
    derived["V"] = {"cached_charts": sum((cache / "visual" / f"{c['chart_id']}.npz").is_file() for c in charts),
                     "total_charts": len(charts), "uncached_policy": "deterministic_on_demand_rendering"}
    return {"views": config["model"]["views"], "data": config["data"], "splits": counts,
            "derived_views": derived, "selection_pair": config["evaluation"]["selection_pair"],
            "run_dir": config["run_dir"], "local_music_chart_loss": False,
            "structure_weight": config["training"].get("structure_weight", 0)}


def preview(config, output, chart_id=None, bars=4):
    import numpy as np
    from PIL import Image
    from music_chart.dataset import read_jsonl, normalize_split
    from .render import render_chart
    from .data import render_config
    rows = read_jsonl(Path(config["data"]["processed_dir"]) / "charts.jsonl")
    candidates = [r for r in rows if r["chart_id"] == chart_id] if chart_id else [r for r in rows if normalize_split(r["split"]) == "train"]
    if not candidates or bars < 1:
        raise ValueError("Unknown chart ID or invalid bar count")
    row = sorted(candidates, key=lambda r: r["chart_id"])[0]
    source = Path(row["chart_cache_path"])
    if not source.is_absolute():
        source = Path(config["data"]["processed_dir"]) / source
    with np.load(source, allow_pickle=False) as cache:
        arrays = {key: cache[key] for key in cache.files}
    images, audit = render_chart(arrays, render_config(config))
    selected = images[:bars].transpose(0, 2, 3, 1)
    gap = np.zeros((selected.shape[1], 8, 3), dtype=np.uint8)
    montage = np.concatenate([part for picture in selected for part in (picture, gap)], axis=1)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(montage).save(destination)
    return {"path": str(destination.resolve()), "chart_id": row["chart_id"],
            "preview_bars": len(selected), "audit": audit,
            "note": "Training-data illustration, never used as a model input montage"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("inspect", "Inspect split and cache coverage without training"),
        ("prepare-visuals", "Cache canonical chart-bar images"),
        ("render-preview", "Export an illustrative training-chart bar montage"),
        ("check-amt", "Check pinned MuScriptor dependencies and weight availability"),
        ("cache-amt", "Extract genuine note events and/or AMT hidden features"),
        ("import-scores", "Import identified note estimates from another extractor"),
        ("train", "Train with whole-example pairing and validation selection"),
        ("evaluate", "Evaluate a completed nondiagnostic checkpoint"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--config", default=str(ROOT / "configs" / "four_view.json"))
        if name in ("prepare-visuals", "cache-amt", "import-scores"):
            command.add_argument("--split", choices=("train", "validation", "test", "all"), default="all")
            command.add_argument("--limit", type=int)
        if name in ("check-amt", "cache-amt"):
            command.add_argument("--download", action="store_true", help="Allow downloading weights with existing authorized access")
        if name == "cache-amt":
            command.add_argument("--views", nargs="+", choices=("S", "H"), default=["S", "H"])
        if name == "import-scores":
            command.add_argument("--input-dir", required=True)
        if name == "render-preview":
            command.add_argument("--chart-id")
            command.add_argument("--bars", type=int, default=4)
            command.add_argument("--output", default=str(ROOT / "artifacts" / "bar_preview.png"))
        if name == "train":
            command.add_argument("--max-steps", type=int)
            command.add_argument("--overfit-recordings", type=int)
            command.add_argument("--resume")
        if name == "evaluate":
            command.add_argument("--checkpoint", required=True)
            command.add_argument("--split", choices=("validation", "test"), default="validation")
            command.add_argument("--output", required=True)
            command.add_argument("--scores-output")
            command.add_argument("--balanced-repeats", type=int, default=0)
            command.add_argument("--bootstrap-samples", type=int, default=0)
        if name in ("inspect", "check-amt"):
            command.add_argument("--output")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "inspect":
        result = inspect(config)
    elif args.command == "prepare-visuals":
        from .data import prepare_visuals
        result = prepare_visuals(config, split=args.split, limit=args.limit)
    elif args.command == "render-preview":
        result = preview(config, args.output, args.chart_id, args.bars)
    elif args.command == "check-amt":
        from .amt import check_amt
        result = check_amt(config, download=args.download)
    elif args.command == "cache-amt":
        from .amt import extract_amt
        if args.download:
            config.setdefault("amt", {})["download"] = True
        result = extract_amt(config, split=args.split, limit=args.limit, views=tuple(args.views))
    elif args.command == "import-scores":
        from .amt import import_scores
        result = import_scores(config, args.input_dir, split=args.split, limit=args.limit)
    elif args.command == "train":
        from .train import train
        result = train(config, max_steps=args.max_steps, resume=args.resume, overfit_recordings=args.overfit_recordings)
    else:
        from .evaluate import evaluate
        result = evaluate(config, args.checkpoint, split=args.split, output=args.output,
                          scores_output=args.scores_output, balanced_repeats=args.balanced_repeats,
                          bootstrap_samples=args.bootstrap_samples)
    if args.command in ("inspect", "check-amt") and args.output:
        from music_chart.audio import atomic_json
        atomic_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
