"""Audit completed checkpoints and reproduce validation without training or test use."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "src")]

import torch
from music_chart.audio import sha256_file
from music_chart.train import _parameter_groups, _scheduler
from fourview.config import load_config
from fourview.evaluate import evaluate
from fourview.models import FourViewModel
from fourview.provenance import verify_checkpoint_inputs
from fourview.status_io import atomic_json


def finite_tree(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(x) for x in value)
    return not isinstance(value, float) or math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_pairs(config):
    views = set(config["model"]["views"])
    music, charts = views & {"A", "S", "H"}, views & {"C", "V"}
    require(music and charts and views <= {"A", "S", "H", "C", "V"}, "Unsupported configured views")
    return {f"{left}-{right}" for left in music for right in charts} | {"fused"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    config = load_config(run / "config.json")
    torch.set_num_threads(int(config["training"].get("num_threads", 4)))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    logs = [json.loads(x) for x in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    steps = [x for x in logs if x["event"] == "train_step"]
    validations = [x for x in logs if x["event"] == "validation"]
    require(steps and validations and finite_tree(logs), "Missing or nonfinite training logs")
    require([x["global_step"] for x in steps] == list(range(1, summary["global_step"] + 1)), "Training step sequence differs")
    require([x["epoch"] for x in validations] == list(range(summary["last_epoch"] + 1)), "Epoch sequence differs")
    best = max(validations, key=lambda x: x["selection_score"])
    require(best["selection_score"] == summary["best_selection_score"], "Best score differs from summary")
    require(validations[-1]["metrics"] == summary["last_evaluation"], "Final metrics differ from summary")
    counts = validations[0]["metrics"]["counts"]
    views = set(config["model"]["views"])
    pairs = expected_pairs(config)
    for row in validations:
        require(set(row["metrics"]["pairs"]) == pairs, "Unexpected validation pairs")
        for value in row["metrics"]["pairs"].values():
            require(value["status"] == "complete" and value["counts"] == counts, "Incomplete or inconsistent gallery")
    report = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": sha256_file(__file__), "run_dir": str(run),
              "views": sorted(views), "expected_pairs": sorted(pairs),
              "test_evaluation_performed": False, "training_performed": False,
              "epochs_completed": len(validations), "optimizer_steps": len(steps),
              "all_logged_metrics_finite": True, "all_validation_galleries_complete": True,
              "validation_counts": counts, "best_epoch_one_based": best["epoch"] + 1,
              "stop_reason": summary["stop_reason"], "checkpoints": {}}
    destination = run / "checkpoint_verification.json"
    atomic_json(destination, report)
    try:
        for name, row in (("best.pt", best), ("latest.pt", validations[-1])):
            path = run / name
            before = sha256_file(path)
            state = torch.load(path, map_location="cpu", weights_only=False)
            require(state["config"] == config, f"{name}: saved configuration differs")
            require(hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() == state["environment"]["config_sha256"], "Configuration hash differs")
            require(state["evaluation"] == row["metrics"] and state["epoch"] == row["epoch"] and state["global_step"] == row["global_step"], "Checkpoint/log mismatch")
            require(not state["provenance"]["smoke_or_diagnostic"] and not state["provenance"]["test_used_for_selection"], "Unexpected checkpoint provenance")
            require(set(state["provenance"]["views"]) == views, "Unexpected views")
            verify_checkpoint_inputs(state["environment"])
            require(finite_tree(state["model"]) and finite_tree(state["optimizer"]), "Nonfinite model or optimizer state")
            model = FourViewModel(config["model"])
            model.load_state_dict(state["model"], strict=True)
            optimizer = torch.optim.AdamW(_parameter_groups(model, config["training"]["weight_decay"]), lr=config["training"]["lr"])
            scheduler = _scheduler(optimizer, state["planned_steps"], config["training"]["warmup_fraction"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler = torch.amp.GradScaler("cuda", enabled=config["training"]["precision"] == "fp16")
            scaler.load_state_dict(state["scaler"])
            for parameter, values in optimizer.state.items():
                for key in ("exp_avg", "exp_avg_sq"):
                    require(values[key].shape == parameter.shape, "Optimizer moment shape differs")
            require(scheduler.last_epoch == state["global_step"], "Scheduler cursor differs")
            require(state["next_epoch"] == state["epoch"] + 1 and state["next_batch"] == 0, "Unexpected resume cursor")
            require(set(state["rng_state"]) == {"python", "numpy", "torch", "cuda"}, "Missing RNG state")
            if name == "latest.pt" and summary["stop_reason"] == "early_stopping":
                require(state["bad_epochs"] == config["training"]["patience"], "Early-stop patience differs")
            expected = state["evaluation"]
            entry = {"sha256": before, "bytes": path.stat().st_size,
                     "epoch_one_based": state["epoch"] + 1, "global_step": state["global_step"],
                     "strict_model_load": True, "model_and_optimizer_finite": True,
                     "optimizer_scheduler_scaler_load": True, "optimizer_moment_shapes_valid": True,
                     "resume_cursor_valid": True, "rng_state_present": True,
                     "checkpoint_matches_training_log": True, "saved_input_hashes_match": True,
                     "verified_input_hashes": sum(len(state["environment"].get(k, {})) for k in ("manifest_sha256", "fourview_input_sha256"))}
            del state, model, optimizer, scheduler, scaler
            gc.collect()
            label = path.stem
            output = run / f"validation_{label}.json"
            scores = run / f"validation_{label}_scores.npz"
            fresh = evaluate(config, path, split="validation", output=output, scores_output=scores,
                             balanced_repeats=20 if label == "best" else 0,
                             bootstrap_samples=1000 if label == "best" else 0)
            differences = []
            def compare(a, b, key=""):
                if isinstance(a, dict):
                    for k, v in a.items():
                        require(k in b, f"Missing fresh metric: {key}.{k}")
                        compare(v, b[k], key + "." + k)
                elif a != b:
                    differences.append({"key": key, "saved": a, "fresh": b})
            compare(expected, fresh)
            require(not differences, f"Validation did not reproduce exactly: {differences[:5]}")
            require(before == sha256_file(path), "Checkpoint changed during verification")
            entry.update(fresh_validation_matches_saved_metrics_exactly=True,
                         validation_report=str(output), scores_output=str(scores),
                         selection_score=fresh["selection_score"])
            report["checkpoints"][name] = entry
            atomic_json(destination, report)
            print(json.dumps({"checkpoint": name, "status": "passed", "epoch": entry["epoch_one_based"], "selection_score": fresh["selection_score"]}), flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        report.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(destination, report)
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        atomic_json(destination, report)
        raise


if __name__ == "__main__":
    main()
