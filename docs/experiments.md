# Running experiments

Run commands from the repository root. The saved-score reproduction in the main README needs no music, model weights or GPU. The commands below rebuild features and train new models using separately obtained inputs. They do not recreate the published checkpoint bytes.

## Environment

Python 3.10 was used for the recorded runs. Install a PyTorch build suitable for your GPU, then install the experiment dependencies:

```sh
python -m pip install -e ".[experiments,amt,dev]"
python -m pytest -q tests/experiments
```

Install FFmpeg and ffprobe on `PATH`. The recorded experiments used an RTX 5070 Ti and BF16 for training and retrieval. The diagnostic benchmarks use FP32 with TF32 disabled. Historical package versions are retained in `experiments/logs/`.

## Rebuild the ranked corpus

Obtain and extract the maps listed in `data/beatmap_ids.txt`, retaining their audio files. Pass the extraction directory to:

```sh
python experiments/prepare_ranked.py --source /path/to/extracted/maps
```

The command verifies the published `.osu` and audio hashes, rebuilds chart features using each audio file's original ranked timing reference, and preserves the released song identities and splits. The output is `artifacts/processed/`. Files downloaded after the experiment may have changed. The command rejects different bytes and reports the affected IDs.

`experiments/prepare_ranked.py` is the public entry point. The original `music_chart.preprocess` command is retained as experiment code but requires the original private collection audit. The public entry point uses the released selection and hashes and records that different provenance route explicitly.

## Extract the audio features

```sh
python experiments/run_experiments.py cache-audio --config configs/mert.json
```

This uses MERT-v1-95M revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`, five-second windows, last-layer features and 4 Hz pooling. Model downloads use the Hugging Face cache. Read the upstream model terms before obtaining weights.

## Extract transcribed notes and render bars

The AMT adapter uses the pinned upstream source directly. Do not install the full upstream application into this environment. Its full application dependency declarations differ from the adapter environment used here, which used NumPy 1.26.4.

```sh
git clone https://github.com/muscriptor/muscriptor.git four_view/vendor/muscriptor
git -C four_view/vendor/muscriptor checkout 2d8f3289cd65b743fb2aee9ce78131214a744ca4
python -c "__import__('pathlib').Path('four_view/vendor/muscriptor/SOURCE_COMMIT').write_text('2d8f3289cd65b743fb2aee9ce78131214a744ca4')"
```

Obtain `model.safetensors` and `config.json` from `MuScriptor/muscriptor-medium` revision `f32236969308476e01fd3aae67357de5feb05a2d`. Place them in `four_view/weights/muscriptor-medium/`. The adapter checks their expected identities.

```sh
python experiments/run_experiments.py fourview check-amt --config four_view/configs/extract_amt_local.json
python experiments/run_experiments.py fourview prepare-visuals --config four_view/configs/extract_amt_local.json
python four_view/scripts/run_amt_extraction.py --config four_view/configs/extract_amt_local.json
python four_view/scripts/run_amt_recovery.py --config four_view/configs/recover_amt.json
python four_view/scripts/finalize_amt_recovery.py --config four_view/configs/recover_amt.json
python four_view/scripts/validate_amt_cache.py --config four_view/configs/recover_amt.json
```

Primary extraction writes `four_view/artifacts/views/`. The recovery pipeline stages the successful outputs and retries failures in `four_view/artifacts/views_recovery_v2/`. The recorded corpus had 766 primary successes, 26 constrained higher-token retries and two cases with ten negative-duration predictions removed in total. New runs may take different recovery routes. The adapter never uses AMT beat detection to replace ranked chart timing.

## Train the matched models

The six configuration files retain the recorded architecture, optimizer, patience, seeds and output naming. Paths are relative to this repository. Training visits each audio file once per epoch and prevents two files from the same song from sharing a minibatch. Checkpoint selection remains the original audio-file-level validation objective.

```sh
python experiments/run_experiments.py fourview train --config four_view/configs/audio_chart_matched.json
python experiments/run_experiments.py fourview train --config four_view/configs/four_view_recovered.json
python experiments/run_experiments.py fourview train --config four_view/configs/audio_chart_matched_seed114514.json
python experiments/run_experiments.py fourview train --config four_view/configs/four_view_recovered_seed114514.json
python experiments/run_experiments.py fourview train --config four_view/configs/audio_chart_matched_seed1919810.json
python experiments/run_experiments.py fourview train --config four_view/configs/four_view_recovered_seed1919810.json
```

Check a completed run with:

```sh
python four_view/scripts/verify_fourview_run.py --run-dir four_view/runs/four_view_recovered_seed20261202
```

Repeat verification for the six run directories. The benchmark runners expect their `best.pt`, `config.json` and completed verification records. Model weights are not distributed in this repository. Numeric logs and recorded checkpoint hashes are included. Fresh training results should be identified as new runs.

## Retrieve with a new checkpoint

```sh
python experiments/run_experiments.py fourview evaluate --config four_view/configs/four_view_recovered.json --checkpoint four_view/runs/four_view_recovered_seed20261202/best.pt --split test --output four_view/runs/four_view_recovered_seed20261202/test.json --scores-output four_view/runs/four_view_recovered_seed20261202/test_scores.npz
```

This original inference command writes audio-file score matrices and its historical file-level summary. `fourview.song_retrieval.song_retrieval_metrics` converts those matrices to song-level metrics by averaging audio-file rows within song. The complete example is `scripts/reproduce_results.py`, which applies the function to the bundled frozen matrices without running inference.

## Temporal and lane benchmarks

With all six newly trained runs available at the configuration paths:

```sh
python four_view/scripts/run_bar_shuffle_benchmark.py prepare --split validation
python four_view/scripts/run_bar_shuffle_benchmark.py evaluate --split validation
python four_view/scripts/run_bar_shuffle_benchmark.py freeze
python four_view/scripts/run_bar_shuffle_benchmark.py prepare --split test
python four_view/scripts/run_bar_shuffle_benchmark.py evaluate --split test
python four_view/scripts/run_quality_extensions.py prepare-lanes --split validation
python four_view/scripts/run_quality_extensions.py score-lanes --split validation
python four_view/scripts/run_quality_extensions.py freeze-lanes
python four_view/scripts/run_quality_extensions.py prepare-lanes --split test
python four_view/scripts/run_quality_extensions.py score-lanes --split test
python experiments/run_experiments.py aggregate-live --temporal four_view/artifacts/bar_shuffle_v1/test --lanes four_view/artifacts/quality_extensions_v1/lanes/test --output results/new-test-song-level
```

The original runners preserve raw per-comparison scores, candidate arrays and engineering gates. Their immediate summary files use historical audio-file weighting. The final `aggregate-live` command produces the current equal-song summaries. It retains the original chart/audio pairing and averages variants within charts, charts within audio files, audio files within songs, then songs equally. Confidence intervals use 10,000 paired song resamples.

## Left-hand concentration

This extension uses the same 96 validation and 107 test originals as the previous diagnostic cohorts. One deterministic candidate per chart maximizes note onsets in lanes 0 and 1. Exact onset and release times, chord sizes and hold durations remain unchanged. A dynamic program prevents lane collisions, including across bar boundaries. Tie-breaking minimizes changed lanes and then changes of lane index within a hand. The objective concerns onset allocation. Hold-duration allocation is reported separately.

After the temporal benchmark has completed:

```sh
python -m pytest -q four_view/tests/test_hand_bias.py four_view/tests/test_hand_bias_benchmark.py tests/test_song_benchmark.py
python four_view/scripts/run_hand_bias_benchmark.py prepare --split validation
python four_view/scripts/run_hand_bias_benchmark.py evaluate --split validation
python four_view/scripts/audit_hand_bias_benchmark.py --split validation
python four_view/scripts/run_hand_bias_benchmark.py freeze
python four_view/scripts/run_hand_bias_benchmark.py prepare --split test
python four_view/scripts/run_hand_bias_benchmark.py evaluate --split test
python four_view/scripts/audit_hand_bias_benchmark.py --split test
```

Outputs are stored in `four_view/artifacts/hand_bias_v1/`. Its summaries already use equal song weighting and 10,000 paired song bootstrap resamples. Validation gates check engineering integrity without a preference threshold. The independent audit verifies the optimum with a separate binary-hand optimizer and reconstructs scores from saved embeddings. Saved-score reproduction includes the validation and test results without requiring the original assets.

## Generated charts

The paper evaluates complete chart-generation pipelines using previously selected outputs from these projects:

- MuGDiffusion: `https://github.com/Keytoyze/Mug-Diffusion`, code revision `c2903d4e3d7216d94ef512a9872bc77423c6e0ac`.
- Mapperatorinator: `https://github.com/OliBomby/Mapperatorinator`, code revision `d31a634710945d74eb8efb72d54c0ea85a6d60c2`, mania checkpoint revision `74f22583400d259bf424819e11027c17933efe54`.

Timing references, difficulty conditioning, candidate selection and cleanup support alignment with the corpus's four-key format, ranked-chart conventions and target difficulty. These procedures are retained as parts of each pipeline. Mapperatorinator receives ranked-reference timing as input context. MuGDiffusion receives audio and chart attributes, and reference timing points are copied at export. Both pipelines target the mean star rating of retained ranked charts for each recording and select seeded candidates within 0.2 stars of that target. MuGDiffusion applies 90-ms minijack cleanup, and common normalization handles invalid, duplicate and hold-boundary events. One retained output per generator falls below three stars within the target tolerance. The released records preserve these exceptions.

The 154 sanitized generation records in `experiments/provenance/generated_pipeline_records.json.gz` retain model settings, candidate selection and postprocessing. Generator source code, their weights, raw charts and audio are external inputs. This repository reproduces the reported comparisons from the saved scores. It does not regenerate the selected outputs with one command.

For the original generation-export layout, `experiments/inventory_generated.py` validates supplied files and constructs the import inventory. Each generator directory contains `<audio_file_id>/original/generated.osu`, its referenced `recording.*`, and `_metadata/generation/<audio_file_id>.json`.

```sh
python experiments/inventory_generated.py --source-root /path/to/generated
python four_view/scripts/prepare_generated_chart_evaluation.py --source-root /path/to/generated
python four_view/scripts/run_quality_extensions.py score-generated --split test
python experiments/run_experiments.py aggregate-live --generated four_view/artifacts/quality_extensions_v1/generated --output results/new-generated-song-level
```

These commands require the completed temporal test benchmark and the exact 77 audio files in its eligible cohort. The importer verifies audio and reference identities, selected-output hashes, target difficulty and timing grids. It makes no new repairs or candidate selection. Other generated cohorts require a separately declared protocol.

## Portable changes

The release preserves the original model, loss, chart encoding, perturbation and metric implementations. New public wrappers locate user-supplied assets and use released IDs and hashes. Configurations use relative paths. The generated importer accepts an explicit source root. Internal `recording_id` means audio-file identity, and legacy `family_id`/`split_group_id` fields store song identity. Public result summaries use song terminology.
