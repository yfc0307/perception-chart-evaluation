"""Regenerate the paper's preference figure from the bundled compact numerical data.

Requires Python 3 and matplotlib. No experiment archive, model weights, audio,
chart files or statistical estimation are needed. Example from this directory:

    python scripts/plot_results.py --output results/recomputed/preferences.pdf

The output path is required to avoid overwriting the manuscript figure by
accident. The supplied JSON contains only existing plotted estimates/intervals,
labels, method identities, and relative source-artifact SHA-256 provenance.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(data: dict, output: Path, preview: Path | None = None) -> None:
    if data["schema_version"] != 1 or data["units"] != "fraction":
        raise ValueError("Unsupported data schema or units")
    methods = data["methods"]
    if len(methods) != 3 or len(data["panels"]) != 2:
        raise ValueError("Expected three methods and two panels")
    for panel in data["panels"]:
        for row in panel["rows"]:
            for method in methods:
                estimate, lower, upper = row["values"][method["id"]]
                if not all(math.isfinite(v) for v in (estimate, lower, upper)):
                    raise ValueError("Nonfinite plotted value")
                if not 0 <= lower <= estimate <= upper <= 1:
                    raise ValueError("Invalid plotted preference interval")
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.family": "DejaVu Sans"})
    height = 2.75 + .25 * max(0, max(len(p["rows"]) for p in data["panels"]) - 5)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, height),
                             gridspec_kw={"width_ratios": [1.10, 1.]})
    handles = []
    for index, (ax, panel) in enumerate(zip(axes, data["panels"])):
        labels = [row["label"] for row in panel["rows"]]
        for j, method in enumerate(methods):
            values = [row["values"][method["id"]] for row in panel["rows"]]
            estimates = [v[0] * 100 for v in values]
            errors = [[100 * (v[0] - v[1]) for v in values],
                      [100 * (v[2] - v[0]) for v in values]]
            positions = [k + (j - 1) * .20 for k in range(len(labels))]
            handle = ax.errorbar(estimates, positions, xerr=errors, fmt="o",
                                 markersize=3.3, capsize=2, color=method["color"],
                                 label=method["label"], linewidth=.9)
            if index == 0:
                handles.append(handle)
        ax.axvline(50, color=".5", linewidth=.8, linestyle="--")
        limits = [100 * endpoint for row in panel["rows"]
                  for method in methods for endpoint in row["values"][method["id"]][1:]]
        lower = max(0, min(30, 10 * math.floor(min(limits) / 10)))
        upper = min(100, max(80, 10 * math.ceil(max(limits) / 10)))
        ax.set(yticks=list(range(len(labels))), yticklabels=labels,
               xlim=(lower, upper), xticks=list(range(lower, upper + 1, 10)),
               xlabel="Preference (%)", title=panel["title"])
        ax.set_ylim(len(labels) - .50, -.50)
        ax.grid(axis="x", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles, [m["label"] for m in methods], loc="upper center",
               ncol=3, frameon=False, bbox_to_anchor=(.54, 1.02))
    fig.tight_layout(rect=(0, 0, 1, .91), w_pad=1.6)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=.02)
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=220, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results/figures/diagnostic_preferences_data.json")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination PDF (or another format supported by Matplotlib)")
    parser.add_argument("--preview", type=Path, help="Optional 220-dpi PNG preview")
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    draw(data, args.output, args.preview)
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
