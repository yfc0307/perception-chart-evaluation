"""Gate a real four-view run with full score coverage, gradients and checkpoints.

The capacity batch contains training examples only. The two-step diagnostic run
uses the ordinary trainer and the full validation gallery. Test examples are
examined for cache coverage only; no test embeddings or retrieval are computed.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "src")]

import numpy as np
import torch

from music_chart.audio import atomic_json, sha256_file
from music_chart.evaluate import move_batch, _autocast
from music_chart.train import resolve_device, resolve_precision, seed_everything, _parameter_groups
from fourview.config import load_config, validate_config
from fourview.data import FourViewDataset, collate_fourview
from fourview.losses import multi_view_loss
from fourview.models import FourViewModel
from fourview.provenance import verify_checkpoint_inputs
from fourview.train import train, view_coverage


def require(condition, message):
    if not condition:
        raise ValueError(message)


def complete_score_coverage(datasets):
    coverage = {split: view_coverage(dataset) for split, dataset in datasets.items()}
    for split, views in coverage.items():
        counts = views.get("S", {})
        require(counts.get("ok") == len(datasets[split]) and counts.get("failed") == 0
                and counts.get("missing") == 0,
                f"Smoke gate requires successful scores for every {split} recording: {counts}")
    return coverage


def training_profiles(dataset, window_seconds):
    require(dataset.split == "train", "Capacity selection must use the training split only")
    profiles = []
    for record in dataset.recordings:
        rid = record["recording_id"]
        with np.load(dataset.view_cache_dir / "scores" / f"{rid}.npz", allow_pickle=False) as cached:
            events, duration = cached["note_events"], float(cached["duration"])
            require(events.ndim == 2 and events.shape[1] == 5, f"Invalid score shape: {rid}")
            if len(events):
                _, counts = np.unique(np.floor(events[:, 0] / window_seconds).astype(np.int64), return_counts=True)
                maximum = int(counts.max())
            else:
                maximum = 0
        variants = []
        for cid in dataset.by_recording[rid]:
            row = dataset._charts[cid]
            if "n_bars" in row:
                bars = int(row["n_bars"])
            else:
                path = Path(row["chart_cache_path"])
                if not path.is_absolute():
                    path = dataset.processed_dir / path
                with np.load(path, allow_pickle=False) as chart:
                    bars = len(chart["bar_hold"])
            variants.append((bars, cid))
        bars, chart_id = max(variants)
        profiles.append({"recording_id": rid, "family_id": record["split_group_id"],
                         "split": "train", "chart_id": chart_id, "chart_bars": bars,
                         "duration_seconds": duration, "score_notes": len(events),
                         "max_notes_per_window": maximum})
    return profiles


def select_capacity_examples(profiles, batch_size, seed, recovered_ids=()):
    """Include independent-family extremes, then fill with reproducible diversity."""
    require(batch_size >= 2, "A contrastive capacity check requires at least two examples")
    require(all(p["split"] == "train" for p in profiles), "Held-out example supplied to capacity selection")
    require(len({p["family_id"] for p in profiles}) >= batch_size, "Not enough training families for the configured batch")
    recovered_ids = set(recovered_ids)
    selected, used_families = [], set()

    def add(profile, reason):
        for previous in selected:
            if previous["recording_id"] == profile["recording_id"]:
                previous["selection_reasons"].append(reason)
                return True
        if len(selected) >= batch_size or profile["family_id"] in used_families:
            return False
        selected.append({**profile, "selection_reasons": [reason]})
        used_families.add(profile["family_id"])
        return True

    # Add a recovered training recording first when supplied. Remaining maxima
    # choose the largest available independent family, not held-out difficulties.
    recovered = sorted((p for p in profiles if p["recording_id"] in recovered_ids),
                       key=lambda p: (-p["max_notes_per_window"], p["recording_id"]))
    if recovered:
        add(recovered[0], "recovered_training_recording")
    for field in ("max_notes_per_window", "duration_seconds", "chart_bars", "score_notes"):
        for profile in sorted(profiles, key=lambda p: (-p[field], p["recording_id"])):
            if add(profile, f"largest_available_{field}"):
                break
    rng = np.random.default_rng(seed)
    for index in rng.permutation(len(profiles)):
        add(profiles[int(index)], "seeded_diverse_training_example")
        if len(selected) == batch_size:
            break
    require(len(selected) == batch_size, "Could not construct a complete independent-family capacity batch")
    return selected


def parameter_group(name):
    if name == "base.logit_scale":
        return "temperature"
    if name.startswith(("base.audio_input.", "base.audio_encoder.", "base.audio_projection.")):
        return "A"
    if name.startswith("base."):
        return "C"
    if name.startswith("score."):
        return "S"
    if name.startswith("visual."):
        return "V"
    return None


def gradient_report(model):
    values = {key: [] for key in ("A", "S", "C", "V", "temperature")}
    missing = {key: [] for key in values}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = parameter_group(name)
        if group is None:
            continue
        if parameter.grad is None:
            missing[group].append(name)
            continue
        require(bool(torch.isfinite(parameter.grad).all()), f"Nonfinite gradient in {name}")
        values[group].append(parameter.grad.detach().float().square().sum())
    result = {}
    for group, squares in values.items():
        require(squares, f"No gradients reached {group}")
        norm = float(torch.stack(squares).sum().sqrt())
        require(math.isfinite(norm) and norm > 0, f"No finite nonzero gradient reached {group}")
        result[group] = {"l2_norm_before_clip": norm, "tensors_with_gradient": len(squares),
                         "parameters_without_gradient": missing[group]}
    return result


def capacity_step(config, dataset, selected, device, precision):
    seed_everything(int(config["training"]["seed"]))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        free_before, total = torch.cuda.mem_get_info(device)
    else:
        free_before = total = None
    started = time.monotonic()
    model = FourViewModel(config["model"]).to(device).train()
    optimizer = torch.optim.AdamW(_parameter_groups(model, float(config["training"].get("weight_decay", .05))),
                                 lr=float(config["training"].get("lr", 3e-4)))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    samples = [dataset.load_pair(p["recording_id"], p["chart_id"]) for p in selected]
    batch = move_batch(collate_fourview(samples), device)
    require(bool(batch["score_available"].all()), "Capacity batch unexpectedly contains an unavailable score")
    optimizer.zero_grad(set_to_none=True)
    with _autocast(device, precision):
        outputs = model(batch)
        loss, statistics = multi_view_loss(outputs, model.logit_scale, batch["recording_ids"])
    require(set(outputs["embeddings"]) == {"A", "S", "C", "V"}, "Unexpected capacity views")
    require(statistics["edge_count"] == 4, "All four contrastive edges must contribute")
    require(set(statistics["edges"]) == {"A-C", "A-V", "S-C", "S-V"}, "Unexpected contrastive edges")
    require(bool(torch.isfinite(loss)), "Nonfinite capacity loss")
    for view, embeddings in outputs["embeddings"].items():
        require(bool(torch.isfinite(embeddings).all()), f"Nonfinite {view} embeddings")
        require(bool(torch.allclose(embeddings.float().norm(dim=1), torch.ones(len(selected), device=device),
                                    atol=2e-3, rtol=2e-3)), f"Unnormalized {view} embeddings")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    gradients = gradient_report(model)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"].get("grad_clip", 1)))
    require(bool(torch.isfinite(norm)), "Nonfinite global gradient norm")
    prefixes = {"A": "base.audio_projection.", "C": "base.chart_projection.",
                "S": "score.projection.", "V": "visual.projection.", "temperature": "base.logit_scale"}
    snapshots = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
                 if any(name.startswith(prefix) for prefix in prefixes.values())}
    scaler.step(optimizer)
    scaler.update()
    changed = {group: any(not torch.equal(snapshots[name], parameter.detach())
                          for name, parameter in model.named_parameters()
                          if name in snapshots and name.startswith(prefix))
               for group, prefix in prefixes.items()}
    require(all(changed.values()), f"An optimizer step did not update every view projection/temperature: {changed}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                  "free_bytes_before": free_before, "total_device_bytes": total}
    else:
        memory = None
    result = {"passed": True, "batch_size": len(selected), "loss": float(loss.detach()),
              "global_gradient_norm_before_clip": float(norm), "gradients": gradients,
              "projection_and_temperature_updated": changed, "loss_statistics": statistics,
              "total_chart_bars": int(len(batch["bar_features"])), "score_notes": int(batch["score_mask"].sum()),
              "memory": memory, "elapsed_seconds": time.monotonic() - started}
    del model, optimizer, scaler, batch, outputs, loss, samples, snapshots
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def read_recovered_ids(path):
    if path is None:
        return []
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, dict):
        value = value.get("failed_recording_ids", value.get("failures"))
    require(isinstance(value, list), "Recovered-ID input must be a list, failures report, or failed_recording_ids report")
    result = [item if isinstance(item, str) else item["recording_id"] for item in value]
    require(all(isinstance(rid, str) for rid in result), "Recovered recording IDs must be strings")
    return sorted(set(result))


def run_smoke(config, run_dir, recovered_ids=()):
    validate_config(config)
    require(set(config["model"]["views"]) == {"A", "S", "C", "V"}, "Smoke gate requires exactly A,S,C,V")
    require(not config["model"].get("structure_enabled", False)
            and float(config["training"].get("structure_weight", 0)) == 0,
            "This gate covers the core four-view model, without the optional structure ablation")
    destination = Path(run_dir).resolve()
    require(not destination.exists() or not any(destination.iterdir()), "Choose a new empty smoke run directory")
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "smoke_report.json"
    report = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": sha256_file(__file__), "run_dir": str(destination),
              "test_used_for_selection_or_model_execution": False,
              "production_training_config_unchanged": True}
    atomic_json(destination / "production_config.json", config)
    atomic_json(report_path, report)
    started = time.monotonic()
    try:
        seed = int(config["training"]["seed"])
        torch.set_num_threads(int(config["training"].get("num_threads", 4)))
        datasets = {split: FourViewDataset(config, split, seed=seed) for split in ("train", "validation", "test")}
        report["stage"] = "coverage"
        report["coverage"] = complete_score_coverage(datasets)
        profiles = training_profiles(datasets["train"], float(config["model"].get("score_window_seconds", 5)))
        selected = select_capacity_examples(profiles, int(config["training"]["batch_size"]), seed, recovered_ids)
        report["capacity_examples"] = selected
        report["stage"] = "capacity_forward_backward"
        atomic_json(report_path, report)
        device = resolve_device(config["training"].get("device", "cuda"))
        precision = resolve_precision(config["training"].get("precision", "bf16"), device)
        report["device"], report["precision"] = str(device), precision
        report["capacity"] = capacity_step(config, datasets["train"], selected, device, precision)
        atomic_json(report_path, report)
        print(json.dumps({"event": "capacity_passed", **report["capacity"]}), flush=True)
        smoke_config = copy.deepcopy(config)
        smoke_config["run_dir"] = str(destination / "diagnostic_training")
        atomic_json(destination / "smoke_training_config.json", smoke_config)
        report["stage"] = "two_training_steps_and_full_validation"
        atomic_json(report_path, report)
        summary = train(smoke_config, max_steps=2)
        require(summary["global_step"] == 2 and summary["stop_reason"] == "max_steps", "Diagnostic trainer did not complete two steps")
        expected_counts = {"audio": len(datasets["validation"]), "recordings": len(datasets["validation"]),
                           "charts": len(datasets["validation"].charts)}
        require(summary["last_evaluation"]["counts"] == expected_counts, "Validation gallery was not complete")
        for pair in ("A-C", "A-V", "S-C", "S-V", "fused"):
            require(summary["last_evaluation"]["pairs"][pair]["status"] == "complete", f"Incomplete validation pair: {pair}")
            require(summary["last_evaluation"]["pairs"][pair]["counts"] == expected_counts, f"Validation gallery differs for {pair}")
        report["diagnostic_training"] = summary
        checkpoint_checks = {}
        for name in ("best.pt", "latest.pt"):
            path = Path(smoke_config["run_dir"]) / name
            state = torch.load(path, map_location="cpu", weights_only=False)
            verify_checkpoint_inputs(state["environment"])
            require(state["provenance"]["smoke_or_diagnostic"], "Diagnostic checkpoint lost its marker")
            require(not state["provenance"]["test_used_for_selection"], "Unexpected test selection provenance")
            restored = FourViewModel(config["model"])
            restored.load_state_dict(state["model"], strict=True)
            require(all(bool(torch.isfinite(p).all()) for p in restored.parameters()), "Checkpoint has nonfinite parameters")
            checkpoint_checks[name] = {"strict_model_load": True, "inputs_unchanged": True,
                                      "sha256": sha256_file(path), "global_step": state["global_step"]}
            del restored, state
        report.update(status="passed", stage="complete", checkpoints=checkpoint_checks,
                      full_production_training_started=False,
                      elapsed_seconds=time.monotonic() - started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(report_path, report)
        print(json.dumps({"event": "four_view_smoke_passed", "report": str(report_path),
                          "validation_counts": expected_counts, "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
        return report
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error),
                      elapsed_seconds=time.monotonic() - started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(report_path, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "four_view.json"))
    parser.add_argument("--run-dir", required=True, help="New empty folder for capacity report and diagnostic checkpoints")
    parser.add_argument("--recovered-ids", help="Original failure report or JSON list; only training IDs can be selected")
    args = parser.parse_args()
    run_smoke(load_config(args.config), args.run_dir, read_recovered_ids(args.recovered_ids))


if __name__ == "__main__":
    main()
