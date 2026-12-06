"""Search a chart/audio catalogue with a trained whole-song model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def verify_extraction_fingerprint(checkpoint, config):
    """Allow a growing catalogue, but never silently change its feature space."""
    saved = checkpoint.get("environment", {}).get("manifest_sha256", {})
    expected = {value for name, value in saved.items() if Path(name).name == "extraction_config.json"}
    current_path = Path(config["data"]["audio_cache_dir"]) / "extraction_config.json"
    actual = hashlib.sha256(current_path.read_bytes()).hexdigest()
    if expected != {actual}:
        raise ValueError("Audio extraction fingerprint differs from checkpoint, or checkpoint has no extraction provenance")


def main(argv=None):
    import torch
    from .audio import MERTExtractor, sha256_file
    from .batching import collate_pairs
    from .dataset import PairDataset
    from .evaluate import move_batch, _autocast
    from .variants import build_model
    from .train import resolve_device, resolve_precision

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--checkpoint", required=True)
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--audio", help="New audio path; processed independently of candidate charts")
    query.add_argument("--chart-id", help="An already preprocessed chart ID")
    parser.add_argument("--gallery-split", choices=["train", "validation", "test", "all"], default="all")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    torch.set_num_threads(config["training"].get("num_threads", 4))
    device = resolve_device(config["training"].get("device", "auto"))
    precision = resolve_precision(config["training"].get("precision", "auto"), device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["config"]["model"] != config["model"]:
        raise ValueError("Model configuration differs from checkpoint")
    verify_extraction_fingerprint(checkpoint, config)
    model = build_model(config["model"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    dataset = PairDataset(config["data"]["processed_dir"], config["data"]["audio_cache_dir"], args.gallery_split)
    batch_size = config.get("evaluation", {}).get("batch_size", 8)
    with torch.inference_mode():
        if args.audio:
            digest = sha256_file(args.audio)
            known = next((r for r in dataset.recordings if r["audio_sha256"] == digest), None)
            if known:
                example = dataset.load_pair(known["recording_id"])
                features, times = example["audio_features"], example["audio_times"]
            else:
                extractor = MERTExtractor(config["audio"])
                saved = Path(config["data"]["audio_cache_dir"]) / "extraction_config.json"
                if json.loads(saved.read_text(encoding="utf-8")) != extractor.fingerprint:
                    raise ValueError("Query extraction differs from gallery feature configuration")
                features, times, _ = extractor.extract(args.audio)
                del extractor
            query_batch = {
                "audio_features": torch.tensor(features, dtype=torch.float32, device=device)[None],
                "audio_times": torch.tensor(times, dtype=torch.float32, device=device)[None],
                "audio_mask": torch.ones(1, len(times), dtype=torch.bool, device=device),
            }
            with _autocast(device, precision):
                query_vector = model.encode_audio(query_batch).float().cpu().numpy()[0]
            candidates = dataset.charts
            vectors = []
            for start in range(0, len(candidates), batch_size):
                pairs = [dataset.load_pair(c["recording_id"], c["chart_id"]) for c in candidates[start:start + batch_size]]
                with _autocast(device, precision):
                    vectors.append(model.encode_chart(move_batch(collate_pairs(pairs), device)).float().cpu().numpy())
            direction = "audio_to_chart"
        else:
            # The query can come from a different split from the catalogue.
            all_data = PairDataset(config["data"]["processed_dir"], config["data"]["audio_cache_dir"], "all")
            chart = next((c for c in all_data.charts if c["chart_id"] == args.chart_id), None)
            if chart is None:
                raise ValueError(f"Unknown chart ID: {args.chart_id}")
            query_batch = move_batch(collate_pairs([all_data.load_pair(chart["recording_id"], chart["chart_id"])]), device)
            with _autocast(device, precision):
                query_vector = model.encode_chart(query_batch).float().cpu().numpy()[0]
            candidates = dataset.recordings
            vectors = []
            for start in range(0, len(candidates), batch_size):
                pairs = [dataset.load_pair(r["recording_id"]) for r in candidates[start:start + batch_size]]
                with _autocast(device, precision):
                    vectors.append(model.encode_audio(move_batch(collate_pairs(pairs), device)).float().cpu().numpy())
            direction = "chart_to_audio"
    scores = np.concatenate(vectors) @ query_vector
    order = np.argsort(-scores, kind="stable")[:args.top_k]
    results = [{"rank": rank + 1, "cosine_similarity": float(scores[index]), **candidates[index]}
               for rank, index in enumerate(order)]
    result = {"direction": direction, "gallery_split": args.gallery_split,
              "gallery_size": len(candidates), "query": args.audio or args.chart_id,
              "checkpoint": str(Path(args.checkpoint).resolve()),
              "score_interpretation": "un-calibrated global association; not chart quality", "results": results}
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
