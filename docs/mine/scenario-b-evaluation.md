# Scenario B — First-Reader Disagreement Prediction

## Objective

Evaluate disagreement prediction after the first expert has scored a record. The target `D_B` is the mean absolute difference between the known first score and the other two observed scores. This complements the signal-only scenario with a second-opinion review setting.

## Methods

The experiment rotates Doctor 1, Doctor 2 and Doctor 3 as first reader, using only that observed score and CTG features/signals as model inputs. Mine evaluates Ridge (`D_B`), Logistic (reader-specific `D_high`) and Ridge_Raters (two unknown-score predictions, whose mean absolute distance from the known score gives S5).

Mine's three model families cover 45 reader-fold combinations, 135 model-fold results, 99,927 held-out prediction rows and 2,160 inner-search records. The integrated evaluation covers six model families, 18 model-reader combinations, 270 model-fold results and 199,854 held-out prediction rows. All use the same [statistical methodology](statistical-methodology.md), with reader-specific targets and synchronized bootstrap draws.

## Results — reader mean

Fold-mean estimates [95% CI], averaged equally across the three first-reader rotations.

| Model | MAE | RMSE | Spearman ρ | AP |
| --- | --- | --- | --- | --- |
| XGBoost | 0.4575 [0.4420, 0.4749] | 0.6956 [0.6579, 0.7320] | 0.9845 [0.9824, 0.9861] | 0.9672 [0.9597, 0.9738] |
| RF | 0.5481 [0.5259, 0.5740] | 0.8841 [0.8317, 0.9352] | 0.9769 [0.9735, 0.9796] | 0.9551 [0.9452, 0.9638] |
| Logistic | N/A | N/A | N/A | 0.8850 [0.8647, 0.9047] |
| Ridge | 1.2836 [1.2494, 1.3236] | 1.6937 [1.6426, 1.7463] | 0.8935 [0.8840, 0.9027] | 0.8449 [0.8232, 0.8680] |
| Ridge_Raters | 1.2827 [1.2486, 1.3220] | 1.6951 [1.6440, 1.7470] | 0.8937 [0.8842, 0.9029] | 0.8450 [0.8233, 0.8679] |
| CNN | 2.0173 [1.9594, 2.0936] | 2.7193 [2.6379, 2.8162] | 0.8328 [0.8233, 0.8414] | 0.8002 [0.7773, 0.8273] |

### Reader-specific AP [95% CI]

| Model | Doctor 1 | Doctor 2 | Doctor 3 |
| --- | --- | --- | --- |
| XGBoost | 0.9635 [0.9545, 0.9715] | 0.9540 [0.9433, 0.9633] | 0.9842 [0.9784, 0.9891] |
| RF | 0.9514 [0.9402, 0.9609] | 0.9381 [0.9234, 0.9507] | 0.9758 [0.9684, 0.9823] |
| Logistic | 0.8896 [0.8672, 0.9128] | 0.8235 [0.7951, 0.8517] | 0.9419 [0.9268, 0.9554] |
| Ridge | 0.8404 [0.8158, 0.8682] | 0.7597 [0.7280, 0.7929] | 0.9347 [0.9190, 0.9492] |
| Ridge_Raters | 0.8409 [0.8165, 0.8684] | 0.7595 [0.7279, 0.7928] | 0.9346 [0.9185, 0.9492] |
| CNN | 0.8030 [0.7760, 0.8320] | 0.7022 [0.6712, 0.7376] | 0.8954 [0.8767, 0.9149] |

### Logistic probability assessment

| First reader | Brier score |
| --- | ---: |
| Doctor 1 | 0.050625 |
| Doctor 2 | 0.069412 |
| Doctor 3 | 0.035131 |
| Reader mean | 0.051723 |

Reliability curves are needed alongside Brier scores to evaluate calibration.

## Interpretation

XGBoost has the strongest observed MAE, RMSE, Spearman and AP, followed by RF. Logistic gives higher AP than both Ridge variants. Doctor 2 has the lowest AP and Doctor 3 the highest across all six families, showing reader-dependent observed performance, not a causal reader effect.

A and B target different quantities. Their error and AP values cannot establish the incremental predictive value of the first-reader score. Unbounded Ridge predictions are retained under the original protocol; see [limitations](integrated-statistical-review.md).

## Reproducibility

Code: [Scenario B models](../../src/mine_scenario_b.py). Results: [Mine model outputs](../../results/2026-12-16/mine-scenario-b/), [reader mean](../../results/2026-12-16/alperen-stage7-report/B-reader-mean.csv), [Doctor 1](../../results/2026-12-16/alperen-stage7-report/B-doctor1/table2.csv), [Doctor 2](../../results/2026-12-16/alperen-stage7-report/B-doctor2/table2.csv), [Doctor 3](../../results/2026-12-16/alperen-stage7-report/B-doctor3/table2.csv). Reader-specific CSV tables retain all regression metrics and CIs.

[Back to research overview](research-overview.md)
