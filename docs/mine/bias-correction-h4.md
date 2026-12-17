# Systematic Reader Bias and Residual Disagreement (H4)

## Objective

H4 asks whether systematic reader scoring tendencies account for part of the measured disagreement, and whether residual disagreement is more predictable from CTG signals after correction. Both target diagnostics and residual-model evaluation are complete.

## Training-only bias correction

Within each training partition, estimate the bias of reader j as the mean of `(doctor_j − doctoravg)`. Subtract this reader-specific estimate from both training and evaluation reader scores. Define `D_adj` as the sample SD of the three adjusted scores. The evaluation partition is never used to fit the bias estimates. Estimate biases independently within inner and outer training partitions. See [statistical methodology](statistical-methodology.md).

## Target diagnostics

Means across the 15 outer folds, in target-score units:

| Target | Training mean | Evaluation mean |
| --- | --- | --- |
| D_SD | 12.292594 | 12.284893 |
| D_adj | 2.436618 | 2.443559 |

The corrected target reduces the mean outer-evaluation disagreement by **80.11%**. This is a descriptive reduction of the disagreement measure, not the fraction of variance explained or a causal estimate.

The shared diagnostics include 540 records across 15 outer and 45 inner partitions, three targets and three thresholds. The range target and alternate thresholds are reported in the [sensitivity report](sensitivity-analysis.md).

## Model evaluation

The direct XGBoost family used in S4 was specified before this comparison. The two targets were fitted separately using the same 90 signal features and 3 × 5 outer grouped folds with 3 inner folds. Reader biases were estimated anew in each inner training partition and again in each outer training partition; evaluation scores were used only to construct evaluation outcomes. The six hyperparameter combinations (learning rate 0.03/0.1, depth 3/5/7), maximum 500 trees, early stopping 20 and median best iteration refit were retained. Selection used mean inner MAE. The run used XGBoost 3.0.2 and two threads. High-disagreement labels use each target's own outer-training 80th percentile, including ties.

Metrics are equally weighted outer-fold means. Skill is 1 minus macro model error divided by macro error of a training-mean baseline, so it accounts for the different target scales. The paired source-group bootstrap uses 2,000 synchronized draws (seed 42), with percentile 95% intervals conditional on fixed held-out predictions.

| Metric | D_SD estimate [95% CI] | D_adj estimate [95% CI] |
| --- | --- | --- |
| mae | 0.461009 [0.447805, 0.475003] | 0.502441 [0.487102, 0.518477] |
| rmse | 0.636288 [0.608608, 0.663490] | 0.692721 [0.663079, 0.721290] |
| spearman | 0.974313 [0.971307, 0.976694] | 0.890186 [0.880791, 0.899771] |
| pr_auc_ap | 0.950475 [0.938598, 0.960111] | 0.932811 [0.919753, 0.945991] |
| mean_disagreement | 12.284893 [12.144680, 12.394162] | 2.443559 [2.373900, 2.532616] |
| mean_baseline_mae | 2.335265 [2.263742, 2.426784] | 1.529752 [1.491825, 1.574301] |
| mean_baseline_rmse | 3.035427 [2.948179, 3.138262] | 1.899481 [1.842216, 1.964180] |
| mae_skill | 0.802588 [0.794995, 0.811550] | 0.671554 [0.659492, 0.684070] |
| rmse_skill | 0.790379 [0.780758, 0.802229] | 0.635310 [0.619085, 0.653613] |

## Paired target comparison

| Metric | Contrast | Estimate [95% CI] |
| --- | --- | --- |
| spearman | D_adj minus D_SD | -0.084128 [-0.092158, -0.075465] |
| pr_auc_ap | D_adj minus D_SD | -0.017664 [-0.033961, -0.000285] |
| mae_skill | D_adj minus D_SD | -0.131034 [-0.140824, -0.121641] |
| rmse_skill | D_adj minus D_SD | -0.155069 [-0.165585, -0.144433] |
| mean_disagreement_reduction_pct | 100*(1-D_adj/D_SD) | 80.109234 [79.252356, 80.756731] |

All 2,000 draws were valid for each reported quantity. The 80.109% reduction (95% CI 79.252–80.757%) is a reduction in mean measured disagreement, not a variance decomposition. H4 is partially supported: systematic scoring-level differences contribute substantially to measured disagreement, but the adjusted target is not more predictable by the prespecified model. Spearman, AP and relative error skill decrease; residual ranking nevertheless remains strong (AP 0.932811). The AP comparison concerns different binary targets. These are nominal intervals, not a simultaneous familywise test of H4 components. Neither reader bias correction nor the predictive result establishes clinical accuracy or causal effects.

## Reproducibility

- [Target diagnostics code](../../src/mine_sensitivity.py) and [diagnostics](../../results/2026-12-16/mine-sensitivity/target_diagnostics.csv).
- [Model code](../../src/mine_h4.py), [tests](../../tests/test_mine_h4.py), [run record](../../results/2026-12-17/mine-h4/run.json), [model summary](../../results/2026-12-17/mine-h4/model_summary.csv), [paired target comparison](../../results/2026-12-17/mine-h4/target_comparison.csv).
- 22,206 held-out predictions, 540 inner-search rows, 60 bias-diagnostic partitions and 30 fitted outer model results. All seven result-file checksums match the run record.

[Back to research overview](research-overview.md)
