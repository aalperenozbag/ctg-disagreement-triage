# Turn 4 · Scenario B integration | 17 December 2026

All six models now have complete predictions for all three first readers. The [coverage file](../results/2026-12-16/alperen-stage7-report/coverage.csv) records 11,103 held-out rows per model and reader. Across 18 combinations this gives 199,854 predictions and 270 model-fold results. These are repeated evaluations of 3,701 segments from 1,357 recording groups.

## Supplementary results

The [reader means](../results/2026-12-16/alperen-stage7-report/B-reader-mean.csv) average the three readers within each outer fold and bootstrap draw. [Table 2](../results/2026-12-16/alperen-stage7-report/table2.md) includes fold dispersion, 95% intervals and separate rotations.

| Model | MAE | RMSE | Spearman | AP |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.458 | 0.696 | 0.985 | 0.967 |
| RF | 0.548 | 0.884 | 0.977 | 0.955 |
| CNN | 2.017 | 2.719 | 0.833 | 0.800 |
| Ridge | 1.284 | 1.694 | 0.893 | 0.845 |
| Ridge_Raters | 1.283 | 1.695 | 0.894 | 0.845 |
| Logistic | — | — | — | 0.885 |

XGBoost had the lowest mean MAE and highest AP in B. Logistic predicted the binary high-disagreement event and had mean fold Brier 0.0517. B measures the mean absolute distance of the two other scores from the known first score. A measures three-reader sample SD. Differences between their metrics cannot establish the incremental value of a first reading.

## Verification and budget handoff

* Used the tracked predictions from PRs #17, #22 and #23 on main snapshot `231f1f2`. Verified all six RF/CNN prediction hashes against Ceyda's checksum list, reader-specific targets, outer assignments, training cutoffs and fold metrics. Recalculated 2,000 group-bootstrap draws with common seed 42.
* Official linear outputs replace provisional S5 and Logistic inputs. S5 uses the mean absolute distance from the known score to the two predicted remaining scores. The 88 predicted doctor3 scores above 100 were retained as submitted (47 with doctor1 known and 41 with doctor2 known). These are unconstrained predictions. No retrospective clipping was applied.
* Each B directory contains `budget_inputs.csv.gz` and `probability.csv.gz`. S4 stays fixed to the prespecified XGBoost model. The [17 December protocol](../docs/stage7-alperen.md) documents how B uses the known reader score in S1 and S2. The subsequent S1 update regenerated all four rotations using outer training medians. Model predictions, S2, labels and Table 2 are unchanged.
