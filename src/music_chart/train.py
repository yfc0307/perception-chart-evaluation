"""Train global audio/chart contrastive retrieval from cached whole-song features."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np


class FamilyBatchSampler:
    """Visit every recording each epoch with at most one member of a family per batch.

    Rare leftover singleton batches are paired with a sampled other-family item,
    rather than dropping recordings. Epoch seeding rotates ordering and fillers.
    """
    def __init__(self, recordings, batch_size, seed=0):
        if batch_size < 2:
            raise ValueError("Contrastive training requires batch_size >= 2.")
        self.families = [str(r["split_group_id"]) for r in recordings]
        if len(set(self.families)) < 2:
            raise ValueError("Training requires at least two independent recording families.")
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.families)))
        rng.shuffle(indices)
        batches, used_families = [], []
        for index in indices:
            family = self.families[index]
            for batch, used in zip(batches, used_families):
                if len(batch) < self.batch_size and family not in used:
                    batch.append(index)
                    used.add(family)
                    break
            else:
                batches.append([index])
                used_families.append({family})
        for batch in batches:
            if len(batch) == 1:
                candidates = [i for i in indices if self.families[i] != self.families[batch[0]]]
                batch.append(rng.choice(candidates))
        rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())


def resolve_device(requested="auto"):
    import torch
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment.")
    return device


def resolve_precision(requested, device):
    import torch
    aliases = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}
    requested = aliases.get(requested, requested)
    if requested not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError(f"Unsupported precision: {requested}")
    if str(device).startswith("cuda"):
        if requested == "auto":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        if requested == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 was requested but this GPU does not support it.")
        return requested
    return "fp32"


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state():
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _atomic_checkpoint(destination, state):
    import torch
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, destination)


def _json_write(destination, value):
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment(config):
    import torch
    versions = {}
    for name in ("numpy", "torch", "transformers", "soundfile", "music-chart-contrastive"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    # Fingerprint immutable data/extraction inputs, not mutable audit or progress
    # reports: rerunning a completed cache job must not invalidate a checkpoint.
    processed = Path(config["data"]["processed_dir"])
    cache = Path(config["data"]["audio_cache_dir"])
    inputs = [processed / name for name in ("charts.jsonl", "recordings.jsonl", "split_manifest.json")]
    inputs.append(cache / "extraction_config.json")
    manifests = {str(path.resolve()): _hash_file(path) for path in inputs if path.is_file()}
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": versions, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch_num_threads": torch.get_num_threads(),
            "manifest_sha256": manifests,
            "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}


def _parameter_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if parameter.ndim <= 1 or name.endswith("bias") else decay).append(parameter)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def _scheduler(optimizer, total_steps, warmup_fraction):
    import torch
    if not 0 <= warmup_fraction < 1:
        raise ValueError("warmup_fraction must be in [0, 1).")
    warmup = int(total_steps * warmup_fraction)
    def factor(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        return .5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(config, *, max_steps=None, resume=None, overfit_recordings=None):
    import torch
    from torch.utils.data import DataLoader
    from .batching import collate_pairs
    from .dataset import PairDataset
    from .models import contrastive_loss
    from .variants import build_model
    from .evaluate import _autocast, evaluate_model, move_batch

    cfg = config["training"]
    num_threads = int(cfg.get("num_threads", 4))
    if num_threads < 1:
        raise ValueError("num_threads must be positive.")
    torch.set_num_threads(num_threads)
    seed = int(cfg.get("seed", 42))
    epochs = int(cfg.get("epochs", 50))
    if epochs < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("epochs and max_steps must be positive.")
    run_dir = Path(config["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "latest.pt").exists() and resume is None:
        raise ValueError("This run already has a checkpoint. Resume it or select a new run_dir.")
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    precision = resolve_precision(cfg.get("precision", "auto"), device)
    data = config["data"]
    dataset = PairDataset(data["processed_dir"], data["audio_cache_dir"], "train", seed=seed)
    if overfit_recordings is not None:
        if overfit_recordings < 2:
            raise ValueError("An overfit diagnostic needs at least two recordings.")
        selected, seen = [], set()
        for record in sorted(dataset.recordings, key=lambda r: str(r["recording_id"])):
            family = str(record["split_group_id"])
            if family not in seen:
                selected.append(str(record["recording_id"]))
                seen.add(family)
            if len(selected) == overfit_recordings:
                break
        if len(selected) != overfit_recordings:
            raise ValueError("Not enough independent recording families for requested overfit subset.")
        dataset = PairDataset(data["processed_dir"], data["audio_cache_dir"], "train", recording_ids=selected, seed=seed)
    is_overfit = overfit_recordings is not None
    evaluation_split = "training_overfit" if is_overfit else "validation"
    checkpoint_selection = "training_diagnostic_only" if is_overfit else "heldout_validation"
    validation = dataset if is_overfit else PairDataset(
        data["processed_dir"], data["audio_cache_dir"], "validation", seed=seed)
    sampler = FamilyBatchSampler(dataset.recordings, int(cfg.get("batch_size", 32)), seed)
    # Exact epoch-dependent schedule length without relying on shuffled batch lengths.
    planned_steps = 0
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        planned_steps += len(sampler)
    sampler.set_epoch(0)
    if max_steps is not None:
        planned_steps = min(planned_steps, max_steps)
    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.AdamW(_parameter_groups(model, float(cfg.get("weight_decay", .01))),
                                 lr=float(cfg.get("lr", 3e-4)))
    scheduler = _scheduler(optimizer, planned_steps, float(cfg.get("warmup_fraction", .05)))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start_epoch, skip_batches, global_step = 0, 0, 0
    best_score, bad_epochs, last_metrics = -float("inf"), 0, None
    provenance = {"smoke_or_diagnostic": max_steps is not None or overfit_recordings is not None,
                  "max_steps": max_steps, "overfit_recordings": overfit_recordings,
                  "seed": seed, "objective": "symmetric_global_song_chart_contrastive_only",
                  "full_song": True, "test_used_for_selection": False,
                  "evaluation_split": evaluation_split, "checkpoint_selection": checkpoint_selection,
                  "architecture": config["model"].get("architecture", "hierarchical"),
                  "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    environment = _environment(config)
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if Path(state["config"]["run_dir"]).resolve() != run_dir.resolve():
            raise ValueError("Resume into the original run_dir so the best checkpoint and logs remain together.")
        for key in ("model", "data", "training"):
            if state["config"].get(key) != config.get(key):
                raise ValueError(f"Resume {key} configuration differs from checkpoint.")
        if state.get("planned_steps") != planned_steps:
            raise ValueError("Resume must preserve the original max_steps/scheduler length.")
        if state.get("provenance", {}).get("overfit_recordings") != overfit_recordings:
            raise ValueError("Resume must preserve the original overfit subset selection.")
        saved_manifests = state.get("environment", {}).get("manifest_sha256")
        if saved_manifests is not None and saved_manifests != environment["manifest_sha256"]:
            raise ValueError("Dataset/cache manifests changed since this checkpoint; start a new run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, skip_batches = state["next_epoch"], state["next_batch"]
        global_step, best_score = state["global_step"], state["best_score"]
        bad_epochs = state["bad_epochs"]
        last_metrics = state.get("evaluation", state.get("validation"))
        provenance = state.get("provenance", provenance)
        _restore_rng(state["rng_state"])
    _json_write(run_dir / "config.json", config)
    _json_write(run_dir / "environment.json", environment)
    # Worker RNG is separate from the model RNG; deterministic dataset chart selection
    # uses epoch/recording IDs, so recreating the loader does not change its choices.
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_pairs,
                        num_workers=int(cfg.get("num_workers", 0)),
                        pin_memory=device.type == "cuda", generator=loader_generator,
                        persistent_workers=False)
    started = time.monotonic()
    stop_reason = "epochs_complete"
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        if max_steps is not None and global_step >= max_steps:
            stop_reason = "max_steps"
            break
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        model.train()
        epoch_loss, epoch_examples, batches_done = 0.0, 0, 0
        for batch_index, batch in enumerate(loader):
            if epoch == start_epoch and batch_index < skip_batches:
                continue
            families = batch["split_group_ids"]
            if len(set(families)) != len(families):
                raise RuntimeError("Family-aware sampler produced a duplicate family within a batch.")
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, precision):
                audio, chart = model(batch)
                loss = contrastive_loss(audio, chart, model.logit_scale, batch["recording_ids"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {batch_index}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip", 1.0)))
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradients at epoch {epoch}, batch {batch_index}.")
            used_lr = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            count = len(batch["recording_ids"])
            epoch_loss += float(loss.detach()) * count
            epoch_examples += count
            batches_done = batch_index + 1
            record = {"event": "train_step", "epoch": epoch, "batch": batch_index,
                      "global_step": global_step, "loss": float(loss.detach()),
                      "lr": used_lr, "grad_norm": float(grad_norm), "batch_size": count,
                      "elapsed_seconds": time.monotonic() - started}
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            if max_steps is not None and global_step >= max_steps:
                stop_reason = "max_steps"
                break
        if not epoch_examples:
            continue
        last_epoch = epoch
        metrics = evaluate_model(model, validation, device=device, precision=precision,
                                  batch_size=int(config.get("evaluation", {}).get("batch_size", 8)))
        metrics["evaluation_split"] = evaluation_split
        metrics["diagnostic"] = is_overfit
        last_metrics = metrics
        score = metrics["selection_score"]
        improved = score > best_score
        if improved:
            best_score, bad_epochs = score, 0
        else:
            bad_epochs += 1
        complete_epoch = batches_done >= len(sampler)
        state = {"format_version": 1, "config": config, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "rng_state": _rng_state(), "epoch": epoch,
                 "next_epoch": epoch + 1 if complete_epoch else epoch,
                 "next_batch": 0 if complete_epoch else batches_done,
                 "global_step": global_step, "planned_steps": planned_steps,
                 "best_score": best_score, "bad_epochs": bad_epochs, "evaluation": metrics,
                 "validation": None if is_overfit else metrics,
                 "provenance": provenance, "environment": environment}
        if improved:
            _atomic_checkpoint(run_dir / "best.pt", state)
        _atomic_checkpoint(run_dir / "latest.pt", state)
        epoch_record = {"event": "training_overfit_diagnostic" if is_overfit else "validation",
                        "evaluation_split": evaluation_split, "epoch": epoch, "global_step": global_step,
                        "train_loss": epoch_loss / epoch_examples, "improved": improved,
                        "metrics": metrics}
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(epoch_record, allow_nan=False) + "\n")
        print(json.dumps(epoch_record, allow_nan=False), flush=True)
        if stop_reason == "max_steps":
            break
        patience = int(cfg.get("patience", 10))
        if patience > 0 and bad_epochs >= patience:
            stop_reason = "early_stopping_training_diagnostic" if is_overfit else "early_stopping_validation"
            break
    summary = {"run_dir": str(run_dir.resolve()), "global_step": global_step, "last_epoch": last_epoch,
               "stop_reason": stop_reason, "precision": precision,
               "device": str(device), "elapsed_seconds": time.monotonic() - started,
               "train_recordings": len(dataset), "evaluation_recordings": len(validation),
               "evaluation_split": evaluation_split, "checkpoint_selection": checkpoint_selection,
               "provenance": provenance, "environment": environment,
               "best_checkpoint": str((run_dir / "best.pt").resolve()),
               "latest_checkpoint": str((run_dir / "latest.pt").resolve())}
    if is_overfit:
        summary["best_training_diagnostic_selection_score"] = best_score if math.isfinite(best_score) else None
        summary["last_training_diagnostic"] = last_metrics
    else:
        summary["best_validation_selection_score"] = best_score if math.isfinite(best_score) else None
        summary["last_validation"] = last_metrics
        summary["validation_recordings"] = len(validation)
    _json_write(run_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--overfit-recordings", type=int)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    summary = train(config, max_steps=args.max_steps, resume=args.resume,
                    overfit_recordings=args.overfit_recordings)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
