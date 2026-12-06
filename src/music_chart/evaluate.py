"""Whole-song, multiple-positive retrieval evaluation; no fitting on test data."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _validated_inputs(similarity, audio_ids, chart_recording_ids, chart_ids=None):
    scores = np.asarray(similarity, dtype=np.float64)
    if any(value is None for value in audio_ids) or any(value is None for value in chart_recording_ids):
        raise ValueError("Recording IDs must not be None.")
    audio_ids = [str(x) for x in audio_ids]
    chart_recording_ids = [str(x) for x in chart_recording_ids]
    if scores.ndim != 2 or scores.shape != (len(audio_ids), len(chart_recording_ids)):
        raise ValueError("Similarity must have shape [number of unique audio, number of charts].")
    if not audio_ids or not chart_recording_ids or not np.isfinite(scores).all():
        raise ValueError("Retrieval requires nonempty galleries and finite similarities.")
    if len(set(audio_ids)) != len(audio_ids) or any(not x for x in audio_ids):
        raise ValueError("Audio IDs must be nonempty and unique.")
    if set(chart_recording_ids) != set(audio_ids):
        raise ValueError("Every audio needs a positive chart and every chart needs its audio in the gallery.")
    if chart_ids is not None:
        if any(value is None for value in chart_ids):
            raise ValueError("Chart IDs must not be None.")
        chart_ids = [str(x) for x in chart_ids]
        if len(chart_ids) != len(chart_recording_ids) or len(set(chart_ids)) != len(chart_ids):
            raise ValueError("Chart IDs must be unique and match the chart gallery length.")
        if any(not x for x in chart_ids):
            raise ValueError("Chart IDs must not be empty.")
    return scores, audio_ids, chart_recording_ids


def _query_statistics(scores, audio_ids, chart_recording_ids):
    """Ties follow gallery order, deterministically, using stable sorting."""
    aid = np.asarray(audio_ids, dtype=object)
    cid = np.asarray(chart_recording_ids, dtype=object)
    relevant = aid[:, None] == cid[None, :]
    a_order = np.argsort(-scores, axis=1, kind="stable")
    a_relevance = np.take_along_axis(relevant, a_order, axis=1)
    precision = np.cumsum(a_relevance, axis=1) / np.arange(1, scores.shape[1] + 1)
    audio_ap = (precision * a_relevance).sum(axis=1) / relevant.sum(axis=1)
    audio_rank = np.argmax(a_relevance, axis=1) + 1
    c_order = np.argsort(-scores.T, axis=1, kind="stable")
    c_relevance = np.take_along_axis(relevant.T, c_order, axis=1)
    chart_rank = np.argmax(c_relevance, axis=1) + 1
    chart_macro_rr = np.asarray([(1.0 / chart_rank[cid == rid]).mean() for rid in aid])
    return audio_ap, audio_rank, chart_rank, chart_macro_rr


def retrieval_metrics(similarity: np.ndarray, audio_ids: Sequence[str],
                      chart_recording_ids: Sequence[str],
                      chart_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """All charts of a recording are positives; macro means equal recording weight.

    Audio hit rate asks whether any correct chart occurs in the top k. Audio AP
    rewards retrieving all correct charts. A chart has exactly one correct audio.
    k is clipped to gallery size. Exact ties are resolved by gallery order.
    """
    scores, aids, cids = _validated_inputs(similarity, audio_ids, chart_recording_ids, chart_ids)
    ap, arank, crank, macro_rr = _query_statistics(scores, aids, cids)
    cids_array = np.asarray(cids, dtype=object)
    a_metrics = {"mAP": float(ap.mean()), "MRR": float((1.0 / arank).mean())}
    c_metrics = {"MRR": float((1.0 / crank).mean()), "macro_MRR": float(macro_rr.mean())}
    for k in (1, 5, 10):
        a_metrics[f"hit_rate@{k}"] = float((arank <= min(k, scores.shape[1])).mean())
        correct = crank <= min(k, scores.shape[0])
        c_metrics[f"recall@{k}"] = float(correct.mean())
        c_metrics[f"macro_recall@{k}"] = float(np.mean([correct[cids_array == rid].mean() for rid in aids]))
    return {
        "audio_to_chart": a_metrics,
        "chart_to_audio": c_metrics,
        "selection_score": float((ap.mean() + macro_rr.mean()) / 2),
        "counts": {"audio": len(aids), "charts": len(cids), "recordings": len(aids)},
        "tie_policy": "stable_gallery_order",
    }


def balanced_gallery_metrics(similarity, audio_ids, chart_recording_ids, *, repeats=20, seed=0):
    """Sensitivity analysis: sample exactly one chart per recording per repeat."""
    scores, aids, cids = _validated_inputs(similarity, audio_ids, chart_recording_ids)
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng = np.random.default_rng(seed)
    cids_array = np.asarray(cids, dtype=object)
    groups = [np.flatnonzero(cids_array == rid) for rid in aids]
    results = []
    for _ in range(repeats):
        columns = np.asarray([rng.choice(group) for group in groups])
        results.append(retrieval_metrics(scores[:, columns], aids, cids_array[columns]))
    summary = {}
    for direction in ("audio_to_chart", "chart_to_audio"):
        summary[direction] = {
            key: {"mean": float(np.mean([r[direction][key] for r in results])),
                  "std": float(np.std([r[direction][key] for r in results]))}
            for key in results[0][direction]
        }
    return {"repeats": repeats, "seed": seed, "charts_per_recording": 1, "metrics": summary}


def family_bootstrap(similarity, audio_ids, chart_recording_ids,
                     recording_families: Mapping[str, str], *, samples=1000, seed=0):
    """Cluster bootstrap of query families conditional on the fixed candidate galleries."""
    scores, aids, cids = _validated_inputs(similarity, audio_ids, chart_recording_ids)
    if samples < 1:
        raise ValueError("samples must be positive")
    if any(rid not in recording_families for rid in aids):
        raise ValueError("Every recording requires a family ID for cluster bootstrap.")
    ap, _, _, macro_rr = _query_statistics(scores, aids, cids)
    family_to_indices = {}
    for index, rid in enumerate(aids):
        family_to_indices.setdefault(str(recording_families[rid]), []).append(index)
    groups = [np.asarray(indices) for _, indices in sorted(family_to_indices.items())]
    rng = np.random.default_rng(seed)
    values = np.empty((samples, 3), dtype=np.float64)
    for i in range(samples):
        selected = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        ma, mc = ap[selected].mean(), macro_rr[selected].mean()
        values[i] = ma, mc, (ma + mc) / 2
    intervals = {}
    point = [ap.mean(), macro_rr.mean(), (ap.mean() + macro_rr.mean()) / 2]
    for col, name in enumerate(("audio_mAP", "chart_macro_MRR", "selection_score")):
        intervals[name] = {"estimate": float(point[col]),
                           "lower_95": float(np.quantile(values[:, col], .025)),
                           "upper_95": float(np.quantile(values[:, col], .975))}
    return {"samples": samples, "seed": seed, "families": len(groups),
            "resampling": "query_family_clusters_with_fixed_candidate_galleries",
            "intervals": intervals}


def move_batch(batch, device):
    import torch
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, np.ndarray):
        return torch.from_numpy(batch).to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {key: move_batch(value, device) for key, value in batch.items()}
    if isinstance(batch, (list, tuple)):
        if not batch or isinstance(batch[0], (str, int, float, bool)):
            return batch
        return type(batch)(move_batch(value, device) for value in batch)
    return batch


def _recording_id(record):
    return str(record["recording_id"])


def _autocast(device, precision):
    import torch
    if str(device).startswith("cuda") and precision in ("bf16", "bfloat16", "fp16", "float16"):
        dtype = torch.bfloat16 if precision in ("bf16", "bfloat16") else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def evaluate_model(model, dataset, *, batch_size=8, device="cpu", precision="fp32",
                   balanced_repeats=0, bootstrap_samples=0, seed=0,
                   scores_output=None, score_metadata=None):
    """Encode unique full audio and ALL charts in a split, in separate galleries."""
    import torch
    from .batching import collate_pairs

    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive.")
    recordings = sorted(dataset.recordings, key=_recording_id)
    aids = [_recording_id(record) for record in recordings]
    aid_set = set(aids)
    charts = sorted((c for c in dataset.charts if str(c["recording_id"]) in aid_set),
                    key=lambda c: str(c["chart_id"]))
    if not recordings or not charts:
        raise ValueError("Evaluation split has no complete recording/chart pairs.")
    cids = [str(c["recording_id"]) for c in charts]
    chart_ids = [str(c["chart_id"]) for c in charts]
    was_training = model.training
    model.eval()
    audio_embeddings, chart_embeddings = [], []
    try:
        with torch.inference_mode():
            for start in range(0, len(aids), batch_size):
                pairs = [dataset.load_pair(rid) for rid in aids[start:start + batch_size]]
                batch = move_batch(collate_pairs(pairs), device)
                with _autocast(device, precision):
                    values = model.encode_audio(batch)
                audio_embeddings.append(values.float().cpu().numpy())
            for start in range(0, len(charts), batch_size):
                pairs = [dataset.load_pair(str(c["recording_id"]), str(c["chart_id"]))
                         for c in charts[start:start + batch_size]]
                batch = move_batch(collate_pairs(pairs), device)
                with _autocast(device, precision):
                    values = model.encode_chart(batch)
                chart_embeddings.append(values.float().cpu().numpy())
    finally:
        model.train(was_training)
    a = np.concatenate(audio_embeddings)
    c = np.concatenate(chart_embeddings)
    # Normalize defensively; checkpoint interfaces should also return unit vectors.
    if np.any(np.linalg.norm(a, axis=1) == 0) or np.any(np.linalg.norm(c, axis=1) == 0):
        raise ValueError("Encoder produced a zero retrieval embedding.")
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    scores = a @ c.T
    if scores_output is not None:
        destination = Path(scores_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            np.savez_compressed(
                stream, scores=scores, audio_ids=np.asarray(aids),
                chart_ids=np.asarray(chart_ids), chart_recording_ids=np.asarray(cids),
                family_ids=np.asarray([str(r["split_group_id"]) for r in recordings]),
                audio_embeddings=a, chart_embeddings=c,
                metadata=json.dumps(score_metadata or {}, sort_keys=True),
            )
    result = retrieval_metrics(scores, aids, cids, chart_ids)
    if balanced_repeats:
        result["balanced_gallery"] = balanced_gallery_metrics(scores, aids, cids, repeats=balanced_repeats, seed=seed)
    if bootstrap_samples:
        families = {str(r["recording_id"]): str(r["split_group_id"]) for r in recordings}
        result["family_bootstrap"] = family_bootstrap(scores, aids, cids, families,
                                                      samples=bootstrap_samples, seed=seed)
    return result


def evaluate(config, checkpoint, *, split="validation", output=None,
             balanced_repeats=0, bootstrap_samples=0, scores_output=None):
    import torch
    from .dataset import PairDataset
    from .variants import build_model
    from .train import _environment, _hash_file, resolve_device, resolve_precision

    if split not in ("validation", "test"):
        raise ValueError("Standalone evaluation supports validation or test only.")
    num_threads = int(config.get("training", {}).get("num_threads", 4))
    if num_threads < 1:
        raise ValueError("num_threads must be positive.")
    torch.set_num_threads(num_threads)
    device = resolve_device(config.get("training", {}).get("device", "auto"))
    precision = resolve_precision(config.get("training", {}).get("precision", "auto"), device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved_config = state.get("config", config)
    if saved_config["model"] != config["model"]:
        raise ValueError("Checkpoint model configuration does not match evaluation configuration.")
    saved_manifests = state.get("environment", {}).get("manifest_sha256")
    if saved_manifests is None:
        raise ValueError("Checkpoint lacks dataset/cache fingerprints needed for auditable evaluation.")
    current_manifests = _environment(config)["manifest_sha256"]
    if saved_manifests != current_manifests:
        raise ValueError("Dataset/cache manifests changed since training; evaluation cannot use this checkpoint.")
    model = build_model(config["model"])
    model.load_state_dict(state["model"])
    model.to(device)
    dataset = PairDataset(config["data"]["processed_dir"], config["data"]["audio_cache_dir"], split,
                          seed=config.get("training", {}).get("seed", 0))
    result = evaluate_model(model, dataset, batch_size=config.get("evaluation", {}).get("batch_size", 8),
                            device=device, precision=precision, balanced_repeats=balanced_repeats,
                            bootstrap_samples=bootstrap_samples,
                            seed=config.get("training", {}).get("seed", 0),
                            scores_output=scores_output,
                            score_metadata={"split": split,
                                            "architecture": config["model"].get("architecture", "hierarchical"),
                                            "checkpoint": str(Path(checkpoint).resolve()),
                                            "checkpoint_sha256": _hash_file(Path(checkpoint)),
                                            "manifest_sha256": current_manifests})
    result.update({"split": split, "checkpoint": str(Path(checkpoint).resolve()),
                   "checkpoint_epoch": state.get("epoch"), "global_step": state.get("global_step"),
                   "provenance": state.get("provenance", {}),
                   "architecture": config["model"].get("architecture", "hierarchical"),
                   "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    if scores_output is not None:
        result["scores_path"] = str(Path(scores_output).resolve())
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output")
    parser.add_argument("--scores-output", help="Save complete scores and IDs for paired comparisons")
    parser.add_argument("--balanced-repeats", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=0)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    result = evaluate(config, args.checkpoint, split=args.split, output=args.output,
                      balanced_repeats=args.balanced_repeats, bootstrap_samples=args.bootstrap_samples,
                      scores_output=args.scores_output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
