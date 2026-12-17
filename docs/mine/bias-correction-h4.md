# Systematic Reader Bias and Residual Disagreement (H4)


## Objective

H4 asks whether systematic reader scoring tendencies account for part of the measured disagreement, and whether residual disagreement is more predictable from CTG signals after correction. The diagnostic part has been completed; model evaluation of the corrected target has not yet been completed.

## Training-only bias correction

Within each training partition, estimate the bias of reader j as the mean of `(doctor_j − doctoravg)`. Subtract this reader-specific estimate from both training and evaluation reader scores. Define `D_adj` as the sample SD of the three adjusted scores. The evaluation partition is never used to fit the bias estimates. Estimate biases independently within inner and outer training partitions. See [statistical methodology](statistical-methodology.md).

## Preliminary target diagnostics

Means across the 15 outer folds, in target-score units:

| Target | Training mean | Evaluation mean |
| --- | --- | --- |
| D_SD | 12.292594 | 12.284893 |
| D_adj | 2.436618 | 2.443559 |

The corrected target reduces the mean outer-evaluation disagreement by **80.11%**. This is a descriptive reduction of the disagreement measure, not the fraction of variance explained or a causal estimate.

The shared diagnostics include 540 records across 15 outer and 45 inner partitions, three targets and three thresholds. The range target and alternate thresholds are reported in the [sensitivity report](sensitivity-analysis.md).

## Interpretation and remaining experiment

The observed reduction supports the first component of H4: substantial systematic differences between reader scoring levels contribute to the measured disagreement. It does not establish that the remaining disagreement is more predictable.

To complete H4, evaluate the same model family separately with `D_SD` and `D_adj` using the shared grouped nested protocol, with model selection restricted to training/inner validation or an explicitly predefined rule. Report MAE, RMSE, Spearman and AP with group-bootstrap intervals. Interpret error in relation to the scale/baseline of each target, because a smaller corrected target alone may reduce absolute errors. Compare the remaining predictive performance and report whether the second component of H4 is supported. No fitted `D_adj` model result is available in this report.

## Reproducibility

Code: [bias/target diagnostics](../../src/mine_sensitivity.py). Results: [target diagnostics](../../results/2026-12-16/mine-sensitivity/target_diagnostics.csv) and [run record](../../results/2026-12-16/mine-sensitivity/target_diagnostics.run.json).

[Back to weekly overview](../mine-week-2.md)
