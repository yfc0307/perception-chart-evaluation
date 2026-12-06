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

## Contribution

- **A reproducible diagnostic benchmark.** Retrieval, temporal rearrangement, timing-preserving lane controls and generator comparisons measure distinct behaviours.
- **An empirical validity audit.** Higher song retrieval does not establish a reliable preference for original temporal organization under the tested interventions.
- **Evidence about layout sensitivity.** Scores change under whole-chart mirroring despite preserved onset and release times. Combined interventions produce different preferences from temporal shuffling alone.
- **An evaluator-dependent generator comparison.** Two-view favours Mapperatorinator over ranked references. Fusion favours ranked references and Mapperatorinator over MuGDiffusion. Human-quality superiority has not been established.

The four-representation design supplies a testable evaluation framework. The current experiments do not validate an autonomous chart-quality judge. Ranked status provides curated references, while synthetic transformations are diagnostic interventions. Not every shuffled fragment is necessarily musically worse, particularly in repetitive passages. A useful next study would validate specific musical-alignment criteria on an independent song cohort.

For background on interpreting uncertainty, see [NIST's confidence interval explanation](https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm) and the [American Statistical Association statement](https://www.amstat.org/asa/files/pdfs/P-ValueStatement.pdf). The absence of a clear effect is not proof that the effect is zero.

The [preference figure](../results/figures/diagnostic_preferences.png) shows all test conditions. To regenerate it with Matplotlib installed, run:

```bash
python scripts/plot_results.py --output results/recomputed/preferences.pdf
```
