# What the results support

A preference rate of 50% means no net preference for the first chart. Wins count as one, losses as zero and score ties as one half. Comparisons are averaged within chart, audio file and song, then songs receive equal weight.

At the strongest temporal-shuffle level, the test results are:

| Evaluator | Original preference | 95% song bootstrap interval |
| --- | ---: | ---: |
| Two-view | 52.05% | 46.53–57.49% |
| Four-view direct | 54.71% | 49.87–59.61% |
| Fusion | 53.63% | 48.21–59.19% |

Every interval includes 50%. The results do not clearly establish a positive temporal preference. They also do not establish equivalence to random scoring. The intervals permit both no net preference and modest positive preferences. These intervals resample songs and condition on the frozen models, chosen candidates and three evaluated training seeds.

The revised four-view estimate changed only slightly, from 54.93% to 54.71%. Its lower interval endpoint changed from 50.19% to 49.87%. The earlier evidence was close to the conventional boundary. Equal song weighting changed the estimate and its uncertainty. The earlier analysis already resampled song groups, but weighted audio files equally inside the estimator.

## Pattern design and timing controls

The perturbations examine how chart patterns are organized and placed against music. Correct snapping and note density leave several aspects of that organization unspecified.

| Intervention | Controlled properties | Evaluation target |
| --- | --- | --- |
| Temporal bar shuffling | Within-bar patterns and compatible timing grids | Placement of patterns against musical passages |
| Bar-wise lane changes | Exact onset/release times, chord sizes and hold durations | Spatial pattern organization and continuity across bars |
| Whole-chart mirroring | Timing and pattern relationships under a consistent reflection | Sensitivity to lane orientation |
| Left-hand concentration | Exact onset/release times, chord sizes and hold durations | Concentrated hand demand and associated pattern changes |

Temporal shuffling moves events to different positions in the recording, even when they remain correctly snapped. Lane-only transformations retain exact event times. A recurring musical motif may be expressed through a recurring chart pattern. Independent lane changes can alter that relationship. The benchmark measures score responses to these interventions. Their effects on musical interpretation and playability require a stated criterion.

## Left-hand concentration

The left-only extension maximizes note onsets in lanes 0 and 1 under collision-free four-lane occupancy. The same 107 test charts across 77 audio files and 74 songs each contribute one candidate. Song-weighted left-onset share increases from 49.99% to 92.65%.

| Evaluator | Original preference, mean ± seed SD | 95% song bootstrap interval |
| --- | ---: | ---: |
| Two-view | 58.26 ± 1.51% | 51.80–64.56% |
| Four-view direct | 61.64 ± 3.35% | 54.58–68.62% |
| Fusion | 58.86 ± 1.54% | 51.35–66.07% |

All three intervals lie above 50%. The models more often prefer ranked originals to charts with concentrated left-hand demand under this intervention. Paired differences between the evaluator configurations remain unresolved. This result supplies evidence of sensitivity to spatial pattern organization with exact timing controlled.

The transformation changes 43.45% of note content across 98.77% of bars on average. Its scope is wider than the temporal intervention, which changes 49.55% of bars at its maximum level. Their preference rates do not isolate differences in evaluator capability at matched perturbation severity. Hand allocation, lane transitions and familiar chart statistics change together. The test measures a response to lane-pattern redistribution. Its music dependence and experienced playability remain unmeasured. Only left-hand bias has been evaluated.

## Complete generation pipelines

MuGDiffusion and Mapperatorinator are evaluated as complete chart-generation pipelines. Timing references, difficulty conditioning, candidate selection and cleanup support alignment with the corpus's four-key format, ranked-chart conventions and target difficulty. Their distinct inference and processing mechanisms remain characteristics of the compared systems.

Target difficulty is the mean star rating of the retained ranked charts for each recording. Both pipelines select candidates within a tolerance of 0.2 stars around that target. The retained exports include one chart per generator below three stars within this tolerance. These exceptions remain in the reported cohort.

The results describe how the same frozen evaluators assess these complete pipelines. Differences in density, hold usage and coverage characterize the outputs and may influence their compatibility scores. Evaluator-dependent source preferences are observed. Human-rated musical quality and playability remain unmeasured. Unknown generator training overlap limits claims about generation for songs unseen by those generators.

## Contribution

- **A reproducible diagnostic benchmark.** Retrieval, temporal rearrangement, timing-preserving lane controls and generator comparisons measure distinct behaviours.
- **An empirical validity audit.** Higher song retrieval does not establish a reliable preference for original temporal organization under the tested interventions.
- **Evidence about layout sensitivity.** Scores change under whole-chart mirroring despite preserved onset and release times. Combined interventions produce different preferences from temporal shuffling alone.
- **A controlled test of concentrated hand demand.** All three scoring configurations favour original charts over maximally left-concentrated candidates, with exact timing and chord sizes preserved.
- **An evaluator-dependent pipeline comparison.** Two-view favours Mapperatorinator over ranked references. Fusion favours ranked references and Mapperatorinator over MuGDiffusion. The generation settings and processing steps are retained as parts of the compared systems.

The four-representation design supplies a testable evaluation framework. The current experiments do not validate an autonomous chart-quality judge. Ranked status provides curated references, while synthetic transformations are diagnostic interventions. Shuffled fragments may retain musical correspondence in repetitive passages. Further automatic diagnostics could examine timing-preserving pattern exchanges, individual-view contributions and additional held-out songs.

For background on interpreting uncertainty, see [NIST's confidence interval explanation](https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm) and the [American Statistical Association statement](https://www.amstat.org/asa/files/pdfs/P-ValueStatement.pdf). The absence of a clear effect is not proof that the effect is zero.

The [preference figure](../results/figures/diagnostic_preferences.png) shows all test conditions. To regenerate it with Matplotlib installed, run:

```bash
python scripts/plot_results.py --output results/recomputed/preferences.pdf
```
