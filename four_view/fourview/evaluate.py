"""Full-gallery retrieval for independent music/chart views and fixed fusion."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from music_chart.evaluate import (
    _autocast, move_batch, retrieval_metrics, balanced_gallery_metrics, family_bootstrap,
)
from music_chart.train import resolve_device, resolve_precision, _hash_file


def fuse_scores(embeddings, availability, music_weights=None, chart_weights=None):
    """Weighted cosine scores; missing views fall back without removing a query.

    Embeddings have independent full audio/chart gallery lengths. Renormalizing
    only over available views never reads target identities or relevance labels.
    """
    music = [v for v in ("A", "S", "H") if v in embeddings]
    chart = [v for v in ("C", "V") if v in embeddings]
    if not music or not chart:
        raise ValueError("Fusion requires music and chart embeddings")
    wm = {v: float((music_weights or {}).get(v, 1.0)) for v in music}
    wc = {v: float((chart_weights or {}).get(v, 1.0)) for v in chart}
    if any(not np.isfinite(w) or w < 0 for w in (*wm.values(), *wc.values())):
        raise ValueError("Fusion weights must be finite and nonnegative")
    shape = (len(embeddings[music[0]]), len(embeddings[chart[0]]))
    numerator, denominator = np.zeros(shape, np.float64), np.zeros(shape, np.float64)
    for m in music:
        for c in chart:
            weight = (wm[m] * wc[c] * availability[m][:, None] * availability[c][None, :])
            numerator += weight * (embeddings[m] @ embeddings[c].T)
            denominator += weight
    if np.any(denominator == 0):
        raise ValueError("No available positive-weight view for some query/candidate pairs")
    return numerator / denominator


def evaluate_model(model, dataset, *, batch_size=8, device="cpu", precision="fp32",
                   selection_pair="A-C", music_weights=None, chart_weights=None,
                   balanced_repeats=0, bootstrap_samples=0, seed=0,
                   scores_output=None, score_metadata=None):
    from .data import collate_fourview
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    recordings = sorted(dataset.recordings, key=lambda r: str(r["recording_id"]))
    charts = sorted(dataset.charts, key=lambda c: str(c["chart_id"]))
    aids = [str(r["recording_id"]) for r in recordings]
    chart_ids = [str(c["chart_id"]) for c in charts]
    cids = [str(c["recording_id"]) for c in charts]
    families = {str(r["recording_id"]): str(r["split_group_id"]) for r in recordings}
    chunks, available_chunks = {}, {}
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for side, items in (("music", recordings), ("chart", charts)):
                for start in range(0, len(items), batch_size):
                    selected = items[start:start + batch_size]
                    samples = [dataset.load_pair(str(x["recording_id"]),
                               str(x["chart_id"]) if side == "chart" else None) for x in selected]
                    batch = move_batch(collate_fourview(samples), device)
                    with _autocast(device, precision):
                        result = model.encode_music(batch) if side == "music" else model.encode_chart(batch)
                    for view, values in result.items():
                        vector = values.float().cpu().numpy()
                        key = {"S": "score_available", "H": "hidden_available"}.get(view)
                        available = batch[key].cpu().numpy().astype(bool) if key else np.ones(len(vector), bool)
                        if not np.isfinite(vector).all():
                            raise ValueError(f"Nonfinite {view} embeddings")
                        norms = np.linalg.norm(vector, axis=1, keepdims=True)
                        if np.any(norms[available] <= 0):
                            raise ValueError(f"Zero {view} embedding for an available view")
                        vector = vector / np.maximum(norms, 1e-12)
                        vector[~available] = 0
                        chunks.setdefault(view, []).append(vector)
                        available_chunks.setdefault(view, []).append(available)
    finally:
        model.train(was_training)
    embeddings = {v: np.concatenate(parts) for v, parts in chunks.items()}
    availability = {v: np.concatenate(parts) for v, parts in available_chunks.items()}
    music = [v for v in ("A", "S", "H") if v in embeddings]
    chart = [v for v in ("C", "V") if v in embeddings]
    pairs, matrices = {}, {}
    def measure(scores):
        result = retrieval_metrics(scores, aids, cids, chart_ids)
        if balanced_repeats:
            result["balanced_gallery"] = balanced_gallery_metrics(scores, aids, cids, repeats=balanced_repeats, seed=seed)
        if bootstrap_samples:
            result["family_bootstrap"] = family_bootstrap(scores, aids, cids, families, samples=bootstrap_samples, seed=seed)
        return result
    for m in music:
        for c in chart:
            name = f"{m}-{c}"
            if not availability[m].all() or not availability[c].all():
                pairs[name] = {"status": "incomplete_view_coverage", "metrics": None,
                               "available_music": int(availability[m].sum()),
                               "available_charts": int(availability[c].sum()),
                               "reason": "No reduced-gallery metric is substituted for the common cohort."}
                continue
            matrices[name] = embeddings[m] @ embeddings[c].T
            pairs[name] = {"status": "complete", **measure(matrices[name])}
    try:
        matrices["fused"] = fuse_scores(embeddings, availability, music_weights, chart_weights)
        pairs["fused"] = {"status": "complete", **measure(matrices["fused"])}
    except ValueError as exc:
        if "No available" not in str(exc):
            raise
        pairs["fused"] = {"status": "incomplete_view_coverage", "metrics": None, "reason": str(exc)}
    if selection_pair not in pairs or pairs[selection_pair]["status"] != "complete":
        raise ValueError(f"Selection pair {selection_pair} does not cover the complete gallery")
    primary = pairs[selection_pair]
    report = {
        "selection_pair": selection_pair, "selection_score": primary["selection_score"],
        "audio_to_chart": primary["audio_to_chart"], "chart_to_audio": primary["chart_to_audio"],
        "counts": primary["counts"], "pairs": pairs,
        "coverage": {v: {"available": int(a.sum()), "total": len(a)} for v, a in availability.items()},
        "fusion": {"music_weights": music_weights or "equal", "chart_weights": chart_weights or "equal",
                   "missing_view_policy": "renormalize_available_views_without_removing_gallery_items"},
    }
    if scores_output:
        path = Path(scores_output)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"audio_ids": np.asarray(aids), "chart_ids": np.asarray(chart_ids),
                   "chart_recording_ids": np.asarray(cids),
                   "family_ids": np.asarray([families[rid] for rid in aids]),
                   "metadata": json.dumps(score_metadata or {}, sort_keys=True)}
        payload.update({f"scores_{key.replace('-', '_')}": value for key, value in matrices.items()})
        payload.update({f"embeddings_{key}": value for key, value in embeddings.items()})
        payload.update({f"available_{key}": value for key, value in availability.items()})
        with path.with_suffix(path.suffix + ".tmp").open("wb") as handle:
            np.savez_compressed(handle, **payload)
        path.with_suffix(path.suffix + ".tmp").replace(path)
    return report


def evaluate(config, checkpoint, *, split="validation", output=None, scores_output=None,
             balanced_repeats=0, bootstrap_samples=0):
    from .data import FourViewDataset
    from .models import FourViewModel
    from .provenance import verify_checkpoint_inputs, verify_dataset_views
    from music_chart.audio import atomic_json
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("data", "model", "render", "evaluation"):
        if state["config"].get(key) != config.get(key):
            raise ValueError(f"Evaluation {key} config differs from checkpoint; use its saved config")
    if state.get("provenance", {}).get("smoke_or_diagnostic"):
        raise ValueError("A smoke/overfit checkpoint cannot be reported as held-out evaluation")
    verify_checkpoint_inputs(state["environment"])
    device = resolve_device(config["training"].get("device", "auto"))
    precision = resolve_precision(config["training"].get("precision", "auto"), device)
    torch.set_num_threads(int(config["training"].get("num_threads", 4)))
    dataset = FourViewDataset(config, split, seed=config["training"].get("seed", 0))
    verify_dataset_views(dataset, state["environment"])
    model = FourViewModel(config["model"]).to(device)
    model.load_state_dict(state["model"], strict=True)
    ev = config.get("evaluation", {})
    result = evaluate_model(model, dataset, batch_size=ev.get("batch_size", 8), device=device,
                            precision=precision, selection_pair=ev.get("selection_pair", "A-C"),
                            music_weights=ev.get("music_weights"), chart_weights=ev.get("chart_weights"),
                            balanced_repeats=balanced_repeats, bootstrap_samples=bootstrap_samples,
                            seed=config["training"].get("seed", 0), scores_output=scores_output,
                            score_metadata={"split": split, "checkpoint_sha256": _hash_file(Path(checkpoint))})
    result.update({"split": split, "checkpoint": str(Path(checkpoint).resolve()),
                   "global_step": state["global_step"], "provenance": state["provenance"]})
    if output:
        atomic_json(output, result)
    return result
