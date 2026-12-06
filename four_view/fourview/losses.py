"""Whole-example cross-view contrast and optional exact bar-view agreement."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from .models import MUSIC_VIEWS, CHART_VIEWS


def multi_positive_contrastive_loss(
    left: Tensor, right: Tensor, logit_scale: Tensor | float,
    left_ids: Sequence[str], right_ids: Sequence[str] | None = None,
) -> Tensor:
    """Symmetric supervised contrast: average log probability of every positive.

All candidates sharing the exact recording ID are positives. Queries with no
positive in the opposite available gallery are excluded, not given a fake label.
This reduces exactly to the existing symmetric CLIP loss for unique pairs.
"""
    right_ids = left_ids if right_ids is None else right_ids
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Embeddings must be [examples, shared_dimension]")
    if len(left_ids) != len(left) or len(right_ids) != len(right) or not len(left) or not len(right):
        raise ValueError("Recording IDs must match nonempty embedding sets")
    positive = torch.tensor([[a == b for b in right_ids] for a in left_ids], dtype=torch.bool, device=left.device)
    if not positive.any():
        raise ValueError("No positive recording correspondence exists for this edge")
    with torch.autocast(device_type=left.device.type, enabled=False):
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError("Contrastive embeddings must be finite")
        scale = torch.as_tensor(logit_scale, device=left.device, dtype=torch.float32)
        if scale.numel() != 1 or not torch.isfinite(scale).all():
            raise ValueError("logit_scale must be a finite scalar")
        scale = scale.clamp(math.log(1e-3), math.log(100.0)).exp()
        logits = scale * (F.normalize(left.float(), dim=-1) @ F.normalize(right.float(), dim=-1).T)

        def directional(scores, positives):
            counts = positives.sum(1)
            valid = counts > 0
            log_probs = scores.log_softmax(dim=1)
            losses = -(log_probs * positives).sum(1) / counts.clamp_min(1)
            return losses[valid].mean()

        return 0.5 * (directional(logits, positive) + directional(logits.T, positive.T))


def vicreg_loss(left: Tensor, right: Tensor, invariance=25.0, variance=25.0, covariance=1.0) -> Tensor:
    """VICReg-style separate bar heads, with no bar-instance negatives.

All bars are retained. A one-bar batch has an agreement term but cannot estimate
cross-example variance/covariance; ordinary training batches contain many bars.
"""
    if left.ndim != 2 or left.shape != right.shape or len(left) == 0:
        raise ValueError("Bar structure pairs need equal nonempty [bars, dimensions] shapes")
    with torch.autocast(device_type=left.device.type, enabled=False):
        x, y = left.float(), right.float()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Bar structure projections must be finite")
        agreement = F.mse_loss(x, y)
        if len(x) < 2:
            return invariance * agreement
        std_x = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
        std_y = torch.sqrt(y.var(dim=0, unbiased=False) + 1e-4)
        spread = 0.5 * (F.relu(1 - std_x).mean() + F.relu(1 - std_y).mean())
        x, y = x - x.mean(0), y - y.mean(0)
        cx, cy = x.T @ x / (len(x) - 1), y.T @ y / (len(y) - 1)
        off = ~torch.eye(cx.shape[0], dtype=torch.bool, device=x.device)
        decorrelation = (cx[off].square().sum() + cy[off].square().sum()) / cx.shape[0]
        return invariance * agreement + variance * spread + covariance * decorrelation


def multi_view_loss(
    outputs: Mapping[str, Any], logit_scale: Tensor | float,
    recording_ids: Sequence[str], structure_weight: float = 0.0,
) -> tuple[Tensor, dict[str, Any]]:
    """Mean supported music-to-chart edge loss; no A-S or C-V global terms."""
    if not math.isfinite(structure_weight) or structure_weight < 0:
        raise ValueError("structure_weight must be finite and nonnegative")
    embeddings = outputs["embeddings"]
    availability = outputs.get("available", {})
    masks = {}
    for view, values in embeddings.items():
        if values.ndim != 2 or len(values) != len(recording_ids):
            raise ValueError("Each view must contain one embedding per batch recording")
        valid = availability.get(view, torch.ones(len(values), dtype=torch.bool, device=values.device))
        if valid.shape != (len(values),):
            raise ValueError("View availability masks must have shape [recordings]")
        masks[view] = valid.bool()
    terms, stats = [], {"edges": {}, "structure_weight": float(structure_weight)}
    for music in MUSIC_VIEWS:
        for chart in CHART_VIEWS:
            if music not in embeddings or chart not in embeddings:
                continue
            left_indices = torch.nonzero(masks[music], as_tuple=False).flatten()
            right_indices = torch.nonzero(masks[chart], as_tuple=False).flatten()
            left_ids = [recording_ids[i] for i in left_indices.tolist()]
            right_ids = [recording_ids[i] for i in right_indices.tolist()]
            key = f"{music}-{chart}"
            if not set(left_ids).intersection(right_ids):
                stats["edges"][key] = {"status": "missing_positive_view", "left": len(left_ids), "right": len(right_ids)}
                continue
            term = multi_positive_contrastive_loss(embeddings[music][left_indices], embeddings[chart][right_indices], logit_scale, left_ids, right_ids)
            terms.append(term)
            stats["edges"][key] = {"loss": float(term.detach()), "left": len(left_ids), "right": len(right_ids)}
    if not terms:
        raise ValueError("No available music-chart edge has positive correspondence")
    global_loss = torch.stack(terms).mean()
    loss = global_loss
    stats["global_loss"] = float(global_loss.detach())
    stats["edge_count"] = len(terms)
    if structure_weight:
        if "structure_pairs" not in outputs:
            raise ValueError("Positive structure_weight requires model structure_enabled=true")
        structure = vicreg_loss(*outputs["structure_pairs"])
        loss = loss + structure_weight * structure
        stats["structure_loss"] = float(structure.detach())
    stats["loss"] = float(loss.detach())
    return loss, stats
