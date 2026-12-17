# Sensitivity to Disagreement Definitions

## Objective

Assess whether the main conclusions remain in the same direction when disagreement is defined using the range of expert scores rather than sample SD, and when the high-disagreement threshold is changed from the upper 20% to the upper 10% or 30%. This is a robustness requirement, not a new model-selection criterion.

## Definitions and preparation

| Definition | Rule |
| --- | --- |
| `D_SD` | Sample SD of three expert scores; primary target |
| `D_range` | Maximum minus minimum of the three scores; alternative target |
| Upper 10% | Training 90th percentile, including ties |
| Upper 20% | Training 80th percentile, including ties; primary definition |
| Upper 30% | Training 70th percentile, including ties |

Thresholds are fitted separately in each inner or outer training partition and transferred unchanged to the corresponding evaluation partition. Canonical target values are preserved. The same grouped splits and inner-only model-selection rule are required when repeating experiments.

## Completed target diagnostics

Mean `D_range` across the outer training folds is **24.556033** and across the outer evaluation folds is **24.540566**. These values describe the target, not predictive performance.

The following ranges summarize the 15 outer training cutoffs. Positive percentages are pooled over fold observations (not independent patient prevalence). Ties and the held-out distribution can make the achieved fraction differ from the nominal upper percentage.

| Target | Definition | Training cutoff range | Training positives | Evaluation positives |
| --- | --- | --- | --- | --- |
| D_SD | Upper 10% | 15.9509–16.0725 | 10.04% | 10.02% |
| D_SD | Upper 20% | 14.7516–14.8253 | 20.03% | 19.96% |
| D_SD | Upper 30% | 13.8098–13.9559 | 30.03% | 30.06% |
| D_range | Upper 10% | 31.9000–32.1000 | 10.08% | 10.05% |
| D_range | Upper 20% | 29.5000–29.6000 | 20.19% | 20.19% |
| D_range | Upper 30% | 27.6000–27.9000 | 30.09% | 30.11% |

The shared diagnostic output covers 540 target/threshold/partition combinations, including the adjusted target used for [H4](bias-correction-h4.md).

## Alternative target and threshold evaluation

For Scenario A, K0 (outer-training mean), K2 (quadratic mapping from inner out-of-fold predicted mean scores) and direct XGBoost were evaluated against D_range. K2 was refitted for the new target. Direct XGBoost used the shared six-combination inner search, 500-tree cap, early stopping 20 and two threads. Twelve of the 15 selected refit tree counts reached the cap; no post hoc search expansion was made. For D_SD threshold sensitivity, frozen K0/K2 full-grid predictions and H4 D_SD XGBoost predictions were reused. Only the training-quantile labels and AP were recalculated, not the regression models. The original training thread counts are retained. All intervals are conditional on fixed outer predictions and 2,000 matched source-group draws (seed 42).

### D_range regression results (upper 20% labels for AP)

| Model | MAE [95% CI] | RMSE [95% CI] | Spearman [95% CI] | AP [95% CI] |
| --- | --- | --- | --- | --- |
| K0 | 4.676103 [4.534002, 4.859292] | 6.071617 [5.897492, 6.277683] | Undefined (constant prediction) | 0.201500 [0.186908, 0.215536] |
| K2 | 4.170986 [4.032060, 4.352201] | 5.801879 [5.611795, 6.028564] | 0.356279 [0.324499, 0.384634] | 0.201371 [0.188303, 0.221790] |
| XGBoost | 0.919004 [0.893108, 0.947792] | 1.270308 [1.214678, 1.325264] | 0.974549 [0.971567, 0.976928] | 0.950798 [0.939174, 0.960122] |

The D_range MAE difference (XGBoost minus K2) is −3.251982 [−3.428325, −3.118861], a 77.97% error reduction. RMSE difference is −4.531572 [−4.755738, −4.343884]; Spearman difference is +0.618269 [0.589478, 0.649616]. XGBoost AP and Spearman remain similar to the primary D_SD values; raw error is not directly comparable across target scales. No formal equivalence claim is made.

### AP across disagreement thresholds

| Target | Upper % | K0 AP [95% CI] | K2 AP [95% CI] | XGBoost AP [95% CI] | XGBoost − K2 AP [95% CI] |
| --- | ---: | --- | --- | --- | --- |
| D_SD | 10 | 0.100856 [0.089565, 0.111824] | 0.093919 [0.084982, 0.111032] | 0.896281 [0.869344, 0.919745] | 0.802362 [0.772399, 0.821694] |
| D_SD | 20 | 0.199343 [0.184479, 0.213214] | 0.199701 [0.186726, 0.220476] | 0.950475 [0.938598, 0.960111] | 0.750775 [0.730129, 0.764172] |
| D_SD | 30 | 0.299575 [0.281831, 0.316365] | 0.335592 [0.318192, 0.360161] | 0.973322 [0.966963, 0.979098] | 0.637731 [0.612882, 0.654850] |
| D_range | 10 | 0.101193 [0.089969, 0.111976] | 0.096042 [0.086297, 0.114067] | 0.900043 [0.874149, 0.922738] | 0.804001 [0.775031, 0.822813] |
| D_range | 20 | 0.201500 [0.186908, 0.215536] | 0.201371 [0.188303, 0.221790] | 0.950798 [0.939174, 0.960122] | 0.749427 [0.729673, 0.762678] |
| D_range | 30 | 0.299992 [0.282102, 0.316727] | 0.333770 [0.317309, 0.358745] | 0.974069 [0.967940, 0.979586] | 0.640299 [0.615398, 0.656820] |

All six AP contrasts have positive nominal 95% intervals. These results support H1's robustness in Scenario A under the studied target and threshold definitions, not all possible definitions or models. AP depends on prevalence; cross-threshold AP changes are not evidence of model improvement.

## Review-budget sensitivity (H2)

The original upper-20% primary results are unchanged. For the original targets, upper-10% and upper-30% labels were recomputed using outer-training quantiles for Scenario A and the three Scenario B reader rotations while keeping strategy rankings fixed. For D_range, only Scenario A was evaluated: S4 uses the newly fitted direct range regressor, S5 uses the maximum minus minimum of the three frozen Ridge_Raters score predictions, S1–S3 retain the original rankings and the oracle uses observed range. S0 uses the same random-review protocol. No further model fitting was performed for this budget analysis. All seven strategies and six budgets (5, 10, 15, 20, 30, 50%) were evaluated.

### Recall at 10% review capacity

Entries are percentages of high-disagreement segments retrieved (not clinical cases detected). B-reader-mean averages the three rotations. S0 point estimates are Monte Carlo means; its intervals refer to expected random review, not variation of one random selection.

| Target / rotation | Upper % | S0 | S1 | S2 | S3 | S4 [95% CI] | S5 [95% CI] | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| D_SD / A | 10 | 9.99 | 5.79 | 6.01 | 44.01 | 80.66 [75.76, 85.74] | 63.24 [58.69, 68.28] | 94.86 |
| D_SD / A | 30 | 9.96 | 7.58 | 5.15 | 27.49 | 33.22 [31.55, 35.43] | 32.69 [31.10, 34.66] | 33.32 |
| D_range / A | 10 | 10.00 | 5.85 | 6.16 | 43.90 | 80.63 [75.96, 85.92] | 63.27 [58.65, 68.33] | 94.88 |
| D_range / A | 20 | 9.97 | 6.09 | 5.07 | 34.24 | 48.94 [45.98, 52.87] | 44.35 [41.78, 47.65] | 49.57 |
| D_range / A | 30 | 9.96 | 7.54 | 5.14 | 27.49 | 33.21 [31.51, 35.39] | 32.65 [31.07, 34.60] | 33.28 |
| D_B / B-reader-mean | 10 | 9.99 | 5.58 | 9.42 | 43.62 | 83.92 [79.30, 88.35] | 65.10 [60.95, 69.91] | 94.91 |
| D_B / B-reader-mean | 30 | 9.96 | 7.78 | 9.04 | 27.40 | 33.22 [31.56, 35.40] | 32.55 [31.01, 34.47] | 33.27 |

### Statistical comparisons

The 936 paired contrasts (312 each for recall, precision and mean selected disagreement) compare S4/S5 with S1/S2. All differences are positive and all reject at family-specific Holm-adjusted alpha 0.05 (adjusted p = 24/2001 ≈ 0.011994). There are 39 separate families of 24 contrasts (four strategy pairs × six budgets, per definition/threshold/rotation/metric). Centered two-sided bootstrap p-values use the +1 correction; the finite 2,000 draws limit resolution. There is no joint multiplicity adjustment across all 936 comparisons. These sensitivity analyses are exploratory, including rows marked primary by the shared budget summarizer; the primary study remains the original upper-20% definition. S0 is not a formal Holm comparator. H2 is supported across these tested alternatives; differences in recall across thresholds reflect different label prevalence and capacity constraints. D_range is not applied to Scenario B, whose disagreement target is defined by the known first reader. Neither analysis evaluates clinical outcomes.

## Reproducibility

- [Target diagnostics](../../results/2026-12-16/mine-sensitivity/target_diagnostics.csv), [target code](../../src/mine_sensitivity.py).
- [Range model code](../../src/mine_range.py), [run](../../results/2026-12-17/mine-range/run.json), [model summary](../../results/2026-12-17/mine-range/model_summary.csv), [paired results](../../results/2026-12-17/mine-range/paired_comparison.csv).
- [Threshold code](../../src/mine_threshold_sensitivity.py), [run](../../results/2026-12-17/mine-threshold/run.json), [summary](../../results/2026-12-17/mine-threshold/model_summary.csv), [paired results](../../results/2026-12-17/mine-threshold/paired_comparison.csv).
- [Budget sensitivity code](../../src/mine_budget_sensitivity.py), [run](../../results/2026-12-17/mine-budget-sensitivity/run.json), [summary](../../results/2026-12-17/mine-budget-sensitivity/budget_summary.csv), [paired results](../../results/2026-12-17/mine-budget-sensitivity/paired_comparisons.csv), [random-relative results](../../results/2026-12-17/mine-budget-sensitivity/relative_to_random.csv).

The range run contains 33,309 predictions, 270 inner-search rows and 44,412 K2 inner out-of-fold mean predictions. The threshold run contains 135 fold metrics. Budget sensitivity contains 6,930 fold results, 1,638 summary rows, 936 contrasts and 468 random-relative gains. Saved summary estimates, bootstrap intervals, p-values and Holm adjustments were independently recalculated from the submitted fold metrics and bootstrap arrays; all agreed. All nine threshold/budget output checksums matched. This is saved-output verification, not independent retraining.

[Back to research overview](research-overview.md)
