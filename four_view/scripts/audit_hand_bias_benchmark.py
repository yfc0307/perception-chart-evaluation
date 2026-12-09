"""Independently audit left-bias candidates and song-weighted frozen scores."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("two_view", "four_view", "fusion")
SEEDS = (114514, 1919810, 20261202)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as value:
        return {key: value[key] for key in value.files}


def maximum_left_onsets(notes):
    """Binary hand-allocation DP, independent of the lane-assignment algorithm.

    State contains only the identities of ongoing holds assigned to the left
    hand. Each hand has two slots. Taps consume slots at their onset group.
    Release-time lane reuse is allowed, matching source chart validity rules.
    """
    groups = defaultdict(list)
    for index, note in enumerate(notes):
        groups[float(note[0])].append(index)
    active = set()
    states = {frozenset(): 0}
    for timestamp, indices in sorted(groups.items()):
        active = {i for i in active if notes[i, 1] > timestamp}
        reduced = {}
        for selected, count in states.items():
            key = selected & active
            reduced[key] = max(reduced.get(key, -1), count)
        following = {}
        for selected, count in reduced.items():
            left_slots = 2 - len(selected)
            right_slots = 2 - (len(active) - len(selected))
            for n_left in range(max(0, len(indices) - right_slots), min(left_slots, len(indices)) + 1):
                for chosen in combinations(indices, n_left):
                    key = selected | frozenset(i for i in chosen if notes[i, 3] == 1)
                    following[key] = max(following.get(key, -1), count + n_left)
        require(bool(following), "No valid binary hand allocation")
        states = following
        active.update(i for i in indices if notes[i, 3] == 1)
    return max(states.values())


def audit_candidate(original, candidate):
    a, b = original["notes"], candidate["notes"]
    require(a.shape == b.shape, "Note count changed")
    require(Counter(map(tuple, a[:, [0, 1, 3]])) == Counter(map(tuple, b[:, [0, 1, 3]])),
            "Exact note times, duration or type changed")
    require(np.isfinite(b).all() and np.isin(b[:, 2], [0, 1, 2, 3]).all(), "Invalid candidate notes")
    for lane in range(4):
        occupied_until = -np.inf
        last_start = -np.inf
        for start, end, _, kind in sorted(b[b[:, 2] == lane].tolist()):
            require(start > last_start and start >= occupied_until, "Lane collision or overlapping hold")
            last_start, occupied_until = start, end if kind else start
    for key in ("event_features", "event_time_ms", "bar_offsets", "bar_features", "bar_bounds_ms", "timing_points"):
        require(np.array_equal(original[key], candidate[key]), f"Timing feature changed: {key}")
    for key in ("event_masks", "bar_hold"):
        popcount = lambda values: np.vectorize(lambda x: int(x).bit_count())(values)
        require(np.array_equal(popcount(original[key]), popcount(candidate[key])), f"Action counts changed: {key}")
    target = maximum_left_onsets(a)
    achieved = int((b[:, 2] < 2).sum())
    require(achieved == target, "Candidate does not maximize left onsets")
    require(achieved >= int((a[:, 2] < 2).sum()), "Left allocation decreased")
    return {"notes": len(a), "original_left_onsets": int((a[:, 2] < 2).sum()),
            "candidate_left_onsets": achieved, "independent_optimum": target}


def audit_scores(directory, manifest):
    rows, summary = read(directory / "scores.json"), read(directory / "summary.json")
    split = manifest["split"]
    conditions = summary["splits"][split]["conditions"]
    require(len(conditions) == 1, "Expected one condition")
    condition, result = next(iter(conditions.items()))
    entries = {e["chart_id"]: e for e in manifest["entries"]}
    require(len(rows) == len(entries) * 9, "Incomplete score rows")
    require(len({(r["seed"], r["method"], r["chart_id"]) for r in rows}) == len(rows), "Duplicate score row")
    values = {}
    checks = 0
    worst = 0.
    score_worst = 0.
    for cid, item in entries.items():
        stored = read(directory / "scored" / f"{cid}.json")
        vector_path = directory / "chart_embeddings" / f"{cid}.npz"
        require(sha(vector_path) == stored["embedding_sha256"], "Embedding hash mismatch")
        chart = arrays(vector_path)
        require(str(chart.pop("signature").item()) == stored["signature"], "Embedding signature mismatch")
        music = arrays(ROOT / "artifacts/bar_shuffle_v1" / split / "music_embeddings" / f"{item['recording_id']}.npz")
        require(all(v.shape == (3, 256) and np.isfinite(v).all() and
                    np.allclose(np.linalg.norm(v, axis=1), 1, atol=5e-6, rtol=0)
                    for v in chart.values()), "Invalid chart embeddings")
        for row in stored["rows"]:
            kind = "two_view" if row["method"] == "two_view" else "four_view"
            key = f"{kind}_{row['seed']}"
            pairs = [("A", "C")] if row["method"] != "fusion" else [("A", "C"), ("A", "V"), ("S", "C"), ("S", "V")]
            calculated = np.mean([chart[f"{key}__{c}"].astype(np.float64) @
                                  music[f"{key}__{a}"].astype(np.float64) for a, c in pairs], axis=0)
            for index, field in enumerate(("original_score", "shuffled_score")):
                error = abs(calculated[index] - row[field])
                require(error < 3e-7, "Score disagrees with independent embedding dot product")
                score_worst = max(score_worst, error)
            require(abs(calculated[0] - calculated[2]) < 1e-5, "Embedding identity control failed")

    def close(actual, expected):
        nonlocal checks, worst
        error = abs(float(actual) - float(expected))
        require(error < 1e-12, f"Metric mismatch {actual} versus {expected}")
        checks += 1
        worst = max(worst, error)

    for seed in SEEDS:
        for method in METHODS:
            files, identities = defaultdict(list), {}
            selected = [r for r in rows if r["seed"] == seed and r["method"] == method]
            require({r["chart_id"] for r in selected} == set(entries), "Method or seed cohort differs")
            for row in selected:
                entry = entries[row["chart_id"]]
                require(row["condition"] == condition and row["split"] == split, "Condition or split differs")
                require(all(row[k] == entry[k] for k in ("chart_id", "recording_id", "family_id")), "Identity mismatch")
                delta = row["original_score"] - row["shuffled_score"]
                require(np.isfinite(delta), "Nonfinite score")
                win, tie = delta > 1e-6, abs(delta) <= 1e-6
                files[row["recording_id"]].append([float(win) + .5 * tie, delta, abs(delta)])
                identities[row["recording_id"]] = row["family_id"]
            songs = defaultdict(list)
            for rid, vectors in files.items():
                songs[identities[rid]].append(np.mean(vectors, axis=0))
            matrix = np.asarray([np.mean(songs[sid], axis=0) for sid in sorted(songs)])
            values[seed, method] = matrix
            metrics = result["per_seed"][str(seed)][method]["metrics"]
            for col, key in enumerate(("pairwise_accuracy", "mean_score_gap", "mean_absolute_score_change")):
                close(matrix[:, col].mean(), metrics[key])
    count = len(next(iter(values.values())))
    draws = np.random.default_rng(20261206).integers(0, count, size=(10000, count))
    averages = {m: np.mean([values[s, m][:, 0] for s in SEEDS], axis=0) for m in METHODS}
    boot = {m: averages[m][draws].mean(axis=1) for m in METHODS}
    for method in METHODS:
        stats = result["across_seeds"][method]["pairwise_accuracy"]
        seed_means = [values[s, method][:, 0].mean() for s in SEEDS]
        close(stats["mean"], np.mean(seed_means))
        close(stats["sample_sd"], np.std(seed_means, ddof=1))
        interval = result["song_bootstrap"]["per_method"][method]["pairwise_accuracy"]
        close(interval["estimate"], averages[method].mean())
        close(interval["lower_95"], np.quantile(boot[method], .025))
        close(interval["upper_95"], np.quantile(boot[method], .975))
        if method != "two_view":
            pair = result["song_bootstrap"]["paired_differences_vs_two_view"][method]["pairwise_accuracy"]
            close(pair["estimate"], (averages[method] - averages["two_view"]).mean())
            close(pair["lower_95"], np.quantile(boot[method] - boot["two_view"], .025))
            close(pair["upper_95"], np.quantile(boot[method] - boot["two_view"], .975))
    return {"score_rows": len(rows), "songs": count, "numeric_checks": checks, "maximum_error": worst,
            "independent_dot_product_maximum_error": score_worst}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/hand_bias_v1")
    args = parser.parse_args()
    directory = args.output / args.split
    manifest = read(directory / "manifest.json")
    details = []
    for item in manifest["entries"]:
        require(sha(item["original"]) == item["original_sha256"], "Original hash mismatch")
        require(len(item["variants"]) == 1, "Expected one left-bias candidate")
        variant = item["variants"][0]
        require(sha(variant["path"]) == variant["sha256"], "Candidate hash mismatch")
        result = audit_candidate(arrays(item["original"]), arrays(variant["path"]))
        details.append({"chart_id": item["chart_id"], **result})
    numeric = audit_scores(directory, manifest)
    report = {"status": "passed", "split": args.split, "charts": len(details), **numeric,
              "independent_binary_hand_optimizer": True, "lane_conflicts": 0,
              "all_candidates_preserve_exact_timing": True, "all_candidates_achieve_maximum_left_onsets": True,
              "manifest_sha256": sha(directory / "manifest.json"), "scores_sha256": sha(directory / "scores.json"),
              "summary_sha256": sha(directory / "summary.json"), "audit_script_sha256": sha(__file__),
              "per_chart": details}
    (directory / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_chart"}, indent=2))


if __name__ == "__main__":
    main()
