# Perception-Inspired Chart Evaluation

Code and results for **Perception-Inspired Evaluation of Rhythm-Game Chart Generators Through Four Complementary Representations**.

The study compares two-view, four-view and fusion evaluators using song retrieval, bar shuffling, lane transformations, left-hand concentration and generated osu!mania charts.

## Reproduce the results

Use Python 3.10 or 3.11.

```bash
pip install -r requirements-eval.txt
python scripts/reproduce_results.py
```

This recomputes the published metrics from included scores. No GPU or model downloads are needed.

## Contents

- `data/beatmap_ids.txt`: all 1,067 ranked Beatmap IDs
- `data/`: song identities, splits and saved scores
- `results/reference/`: published song-level results
- `experiments/logs/`: six training runs
- `src/music_chart/` and `four_view/`: experiment and benchmark code
- [Experiment instructions](docs/experiments.md)
- [Results and interpretation](docs/interpretation.md)

The dataset contains 780 songs and 794 audio files. Songs receive equal weight in evaluation. Music, chart files and model weights are not included.

Original code is MIT licensed. See [third-party sources](THIRD_PARTY.md).
