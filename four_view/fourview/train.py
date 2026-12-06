"""Train isolated multi-view models, selecting only on the fixed validation split."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from music_chart.train import (
    FamilyBatchSampler, resolve_device, resolve_precision, seed_everything,
    _parameter_groups, _scheduler, _rng_state, _restore_rng, _atomic_checkpoint,
)
from music_chart.audio import atomic_json
from music_chart.evaluate import move_batch, _autocast


def view_coverage(dataset):
    from .data import _read_metadata
    result = {}
    for view, folder in (("S", "scores"), ("H", "hidden")):
        if view not in dataset.views:
            continue
        counts = {"ok": 0, "failed": 0, "missing": 0}
        for record in dataset.recordings:
            path = dataset.view_cache_dir / folder / f"{record['recording_id']}.npz"
            counts[_read_metadata(path)["status"] if path.is_file() else "missing"] += 1
        result[view] = counts
    return result


def train(config, *, max_steps=None, resume=None, overfit_recordings=None):
    from .data import FourViewDataset, collate_fourview
    from .models import FourViewModel
    from .losses import multi_view_loss
    from .evaluate import evaluate_model
    from .provenance import environment, verify_checkpoint_inputs
    from .config import validate_config

    validate_config(config)
    cfg = config["training"]
    seed = int(cfg.get("seed", 20261202))
    threads, epochs = int(cfg.get("num_threads", 4)), int(cfg.get("epochs", 50))
    if threads < 1 or epochs < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("num_threads, epochs, and max_steps must be positive")
    torch.set_num_threads(threads)
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    precision = resolve_precision(cfg.get("precision", "auto"), device)
    run_dir = Path(config["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "latest.pt").exists() and resume is None:
        raise ValueError("Existing checkpoint: use --resume or choose a new run_dir")
    selected = None
    if overfit_recordings is not None:
        if overfit_recordings < 2:
            raise ValueError("Overfit checks require at least two recording families")
        # Choose IDs before constructing the view dataset: a small smoke check
        # should require only its own caches, not every training recording.
        from music_chart.dataset import read_jsonl, normalize_split
        records = read_jsonl(Path(config["data"]["processed_dir"]) / "recordings.jsonl")
        selected, seen = [], set()
        for r in sorted(records, key=lambda x: x["recording_id"]):
            if normalize_split(r["split"]) == "train" and r["split_group_id"] not in seen:
                selected.append(r["recording_id"])
                seen.add(r["split_group_id"])
            if len(selected) == overfit_recordings:
                break
        if len(selected) != overfit_recordings:
            raise ValueError("Insufficient independent training families")
    dataset = FourViewDataset(config, "train", recording_ids=selected, seed=seed)
    is_overfit = overfit_recordings is not None
    validation = dataset if is_overfit else FourViewDataset(config, "validation", seed=seed)
    coverage = {"train": view_coverage(dataset), "evaluation": view_coverage(validation)}
    if not is_overfit and max_steps is None:
        for split, views in coverage.items():
            for view, counts in views.items():
                if counts["ok"] == 0:
                    raise ValueError(f"Configured {view} view has no successful {split} extraction; cannot label this a full-view experiment")
    sampler = FamilyBatchSampler(dataset.recordings, int(cfg.get("batch_size", 16)), seed)
    planned_steps = 0
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        planned_steps += len(sampler)
    if max_steps is not None:
        planned_steps = min(planned_steps, max_steps)
    sampler.set_epoch(0)
    model = FourViewModel(config["model"]).to(device)
    optimizer = torch.optim.AdamW(_parameter_groups(model, float(cfg.get("weight_decay", .05))),
                                 lr=float(cfg.get("lr", 3e-4)))
    scheduler = _scheduler(optimizer, planned_steps, float(cfg.get("warmup_fraction", .05)))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    structure_weight = float(cfg.get("structure_weight", 0))
    if structure_weight and not config["model"].get("structure_enabled", False):
        raise ValueError("structure_weight>0 requires model.structure_enabled=true")
    provenance = {
        "framework": "fourview_v1", "views": list(model.views),
        "smoke_or_diagnostic": max_steps is not None or is_overfit,
        "overfit_recordings": overfit_recordings, "max_steps": max_steps,
        "test_used_for_selection": False, "full_song": True,
        "music_chart_supervision": "whole_example_only", "structure_weight": structure_weight,
        "evaluation_split": "training_overfit" if is_overfit else "validation",
        "checkpoint_selection": "training_diagnostic_only" if is_overfit else "heldout_validation",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "view_coverage": coverage,
    }
    env = environment(config, (dataset, validation))
    start_epoch = skip_batches = global_step = bad_epochs = 0
    best_score, last_metrics = -math.inf, None
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["config"] != config or state["planned_steps"] != planned_steps:
            raise ValueError("Resume must preserve configuration, run_dir, and schedule")
        if state["provenance"]["overfit_recordings"] != overfit_recordings:
            raise ValueError("Resume must preserve the overfit subset")
        verify_checkpoint_inputs(state["environment"])
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, skip_batches = state["next_epoch"], state["next_batch"]
        global_step, best_score, bad_epochs = state["global_step"], state["best_score"], state["bad_epochs"]
        last_metrics = state["evaluation"]
        _restore_rng(state["rng_state"])
    atomic_json(run_dir / "config.json", config)
    atomic_json(run_dir / "environment.json", env)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fourview,
                        num_workers=int(cfg.get("num_workers", 0)), pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(seed), persistent_workers=False)
    started = time.monotonic()
    reason, last_epoch = "epochs_complete", start_epoch - 1
    def log(value):
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, allow_nan=False) + "\n")
    ev = config.get("evaluation", {})
    for epoch in range(start_epoch, epochs):
        if max_steps is not None and global_step >= max_steps:
            reason = "max_steps"
            break
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        model.train()
        total_loss, examples, batches_done = 0.0, 0, 0
        for batch_index, batch in enumerate(loader):
            if epoch == start_epoch and batch_index < skip_batches:
                continue
            if len(set(batch["split_group_ids"])) != len(batch["split_group_ids"]):
                raise RuntimeError("Family sampler produced a duplicate family")
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, precision):
                outputs = model(batch, return_bars=structure_weight > 0)
                loss, statistics = multi_view_loss(outputs, model.logit_scale, batch["recording_ids"],
                                                  structure_weight=structure_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite multi-view loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip", 1.0)))
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Nonfinite multi-view gradients")
            lr = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            count = len(batch["recording_ids"])
            total_loss += float(loss.detach()) * count
            examples += count
            batches_done = batch_index + 1
            log({"event": "train_step", "epoch": epoch, "batch": batch_index,
                 "global_step": global_step, "loss": float(loss.detach()), "details": statistics,
                 "batch_size": count, "grad_norm": float(grad_norm), "lr": lr,
                 "elapsed_seconds": time.monotonic() - started})
            if max_steps is not None and global_step >= max_steps:
                reason = "max_steps"
                break
        if not examples:
            continue
        last_epoch = epoch
        last_metrics = evaluate_model(model, validation, batch_size=int(ev.get("batch_size", 8)),
                                      device=device, precision=precision,
                                      selection_pair=ev.get("selection_pair", "A-C"),
                                      music_weights=ev.get("music_weights"), chart_weights=ev.get("chart_weights"))
        score = last_metrics["selection_score"]
        improved = score > best_score
        best_score, bad_epochs = (score, 0) if improved else (best_score, bad_epochs + 1)
        complete_epoch = batches_done >= len(sampler)
        state = {
            "format_version": 1, "config": config, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "rng_state": _rng_state(), "epoch": epoch,
            "next_epoch": epoch + 1 if complete_epoch else epoch,
            "next_batch": 0 if complete_epoch else batches_done,
            "global_step": global_step, "planned_steps": planned_steps,
            "best_score": best_score, "bad_epochs": bad_epochs, "evaluation": last_metrics,
            "provenance": provenance, "environment": env,
        }
        if improved:
            _atomic_checkpoint(run_dir / "best.pt", state)
        _atomic_checkpoint(run_dir / "latest.pt", state)
        record = {"event": provenance["evaluation_split"], "epoch": epoch, "global_step": global_step,
                  "train_loss": total_loss / examples, "selection_score": score,
                  "improved": improved, "metrics": last_metrics}
        log(record)
        print(json.dumps({k: v for k, v in record.items() if k != "metrics"}), flush=True)
        if reason == "max_steps":
            break
        if int(cfg.get("patience", 8)) > 0 and bad_epochs >= int(cfg.get("patience", 8)):
            reason = "early_stopping"
            break
    summary = {"run_dir": str(run_dir.resolve()), "global_step": global_step,
               "last_epoch": last_epoch, "stop_reason": reason, "device": str(device), "precision": precision,
               "elapsed_seconds": time.monotonic() - started, "provenance": provenance,
               "best_selection_score": best_score if math.isfinite(best_score) else None,
               "train_recordings": len(dataset), "evaluation_recordings": len(validation),
               "last_evaluation": last_metrics, "best_checkpoint": str(run_dir / "best.pt")}
    atomic_json(run_dir / "summary.json", summary)
    return summary
