# Budget-Based Review Prioritization (H2)


## Objective

Determine which review strategy captures the most high-disagreement CTG segments under fixed second-opinion review capacities. H2 predicts improved recall over random and uncertainty-based selection, especially at 5%, 10% and 20% budgets. Scenario A is primary; the three Scenario B rotations provide complementary evidence.

## Ranking and evaluation protocol

In each outer test fold, rank by descending strategy score, breaking ties by ascending `sequence_id`. Review the top `k = max(1, floor(N × budget_percent / 100))` segments, using budgets 5%, 10%, 15%, 20%, 30% and 50%. The minimum-one rule does not change the floor for the observed folds. Compute recall, precision and mean observed disagreement using the corresponding training-defined `D_high` and continuous target.

| Strategy | Ranking score |
| --- | --- |
| S0 | Random selection; mean over 1,000 independent permutations per fold |
| S1 | Negative absolute distance from the outer-training `doctoravg` median |
| S2 | Sample variance of five XGBoost predictions of `doctoravg` (ddof = 1) |
| S3 | Mean raw missing percentage over FHR and UA; signal-quality/loss control |
| S4 | Preselected direct XGBoost predicted disagreement |
| S5 | Predicted reader-score sample SD in A; mean absolute distance from the known score to the two unknown predicted scores in B |
| Oracle | Observed disagreement; retrospective reference only |

S1 uses `-abs(predicted_doctoravg - training_median)`; the 15 training medians range from 74.000 to 74.233. The center of 50 was replaced before formal inference, consistent with the guideline, without retraining the frozen models. All 60 rotation-fold configurations passed the corrected-center check. In B, S1/S2 models receive the known first-reader score together with signals, but not the other observed test scores or observed test average; no extra post-prediction weighting is applied to the known score.

## Statistical inference

Recall is the primary budget metric; precision and mean selected disagreement are secondary. Use 2,000 synchronized source-group bootstrap draws (seed 42). Recompute review capacity and top-k selection under each resample, retaining group multiplicities and partial boundary copies. Report nominal percentile 95% CIs with at least 95% valid draws, using equal-fold means and synchronized, unweighted B reader means.

S0 point estimates use the official 1,000 permutations. S0 intervals instead target the conditional expected random review performance: recall = k/N when positives exist, precision = P/N, and mean disagreement = the weighted fold mean. These estimands are stored separately. Ratios to S0 use ratios of macro recall means; their CIs target ratios to expected random review, not a single random ranking or Monte Carlo variation.

Use paired differences for S4−S1, S4−S2, S5−S1 and S5−S2. For a difference estimate d and paired bootstrap replicates d*, the approximate two-sided null-centered p-value is `(1 + count(|d* − d| ≥ |d|)) / (B_valid + 1)`. Apply Holm correction within each rotation/metric family (4 contrasts × 6 budgets = 24 tests, alpha 0.05). A recall is primary; B reader-mean recall is complementary; the remaining reader-specific and other metric families are secondary. The 15 families are not jointly adjusted. CIs are nominal rather than simultaneous. No prespecified Holm test compares S4/S5 directly to S0 or each other.

## Results — recall across all budgets

All cells are percentages. S0 gives the simulated point estimate only; deterministic strategies report estimate [95% CI]. Expected-random CIs are separately retained in the official CSV. Oracle is not a deployable strategy.

### Scenario A

| Budget | S0 | S1 | S2 | S3 | S4 | S5 | Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5% | 4.95 | 2.39 [1.65, 3.26] | 3.05 [2.06, 3.87] | 19.60 [18.12, 21.70] | 24.68 [23.14, 26.91] | 23.38 [21.78, 25.42] | 24.87 [23.30, 27.10] |
| 10% | 9.97 | 6.16 [4.67, 7.41] | 5.09 [3.89, 6.38] | 34.46 [32.13, 37.23] | 49.58 [46.38, 53.45] | 44.85 [42.28, 48.19] | 50.11 [47.01, 54.52] |
| 15% | 14.97 | 9.00 [7.62, 10.84] | 7.75 [6.14, 9.26] | 44.39 [41.64, 47.57] | 71.61 [67.69, 76.23] | 63.62 [60.56, 67.44] | 75.26 [70.60, 81.70] |
| 20% | 19.97 | 12.75 [10.77, 14.68] | 10.76 [8.76, 12.27] | 52.12 [49.32, 55.52] | 87.00 [83.85, 90.18] | 76.84 [74.16, 80.54] | 97.59 [92.47, 99.18] |
| 30% | 29.96 | 19.96 [17.87, 22.42] | 16.54 [14.37, 18.50] | 65.73 [62.79, 68.96] | 98.45 [97.40, 99.24] | 92.14 [89.81, 94.05] | 100.00 [100.00, 100.00] |
| 50% | 49.97 | 40.74 [37.55, 44.28] | 31.79 [29.09, 33.77] | 83.83 [81.46, 86.41] | 100.00 [100.00, 100.00] | 98.71 [97.77, 99.44] | 100.00 [100.00, 100.00] |

### Scenario B — reader mean

| Budget | S0 | S1 | S2 | S3 | S4 | S5 | Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5% | 4.95 | 3.24 [2.47, 3.96] | 4.66 [3.59, 5.52] | 19.19 [17.79, 21.26] | 24.67 [23.17, 26.82] | 23.18 [21.70, 25.11] | 24.69 [23.19, 26.85] |
| 10% | 9.96 | 5.68 [4.56, 6.90] | 9.39 [7.98, 10.61] | 33.97 [31.65, 36.65] | 49.45 [46.44, 53.40] | 44.76 [42.23, 47.85] | 49.73 [46.70, 54.05] |
| 15% | 14.96 | 8.44 [7.07, 9.97] | 14.11 [12.54, 15.67] | 43.74 [41.16, 46.90] | 72.48 [68.44, 77.07] | 63.76 [60.67, 67.48] | 74.69 [70.26, 81.05] |
| 20% | 19.97 | 11.19 [9.62, 13.03] | 19.44 [17.54, 21.11] | 51.59 [48.92, 54.86] | 89.64 [86.05, 92.30] | 78.15 [75.07, 81.17] | 96.90 [91.81, 98.85] |
| 30% | 29.97 | 18.41 [16.26, 20.81] | 30.33 [28.38, 32.21] | 65.04 [62.03, 68.28] | 98.92 [98.15, 99.33] | 91.57 [89.77, 93.46] | 100.00 [100.00, 100.00] |
| 50% | 49.97 | 37.86 [34.96, 40.90] | 53.14 [51.27, 54.76] | 83.43 [81.13, 86.01] | 100.00 [99.96, 100.00] | 98.43 [97.59, 99.02] | 100.00 [100.00, 100.00] |

## Results — 10% review capacity

Recall and precision are percentages; mean selected disagreement is in target-score units. Cells report estimate [95% CI], except S0, which is the simulated point estimate.

| Scenario | Strategy | Recall | Precision | Mean selected disagreement |
| --- | --- | --- | --- | --- |
| A | S0 | 9.97 | 19.98 | 12.29 |
| A | S1 | 6.16 [4.67, 7.41] | 12.42 [9.22, 15.26] | 12.75 [12.50, 12.95] |
| A | S2 | 5.09 [3.89, 6.38] | 10.23 [7.70, 13.00] | 10.12 [9.79, 10.45] |
| A | S3 | 34.46 [32.13, 37.23] | 68.95 [63.73, 73.67] | 15.37 [15.09, 15.58] |
| A | S4 | 49.58 [46.38, 53.45] | 98.96 [97.14, 99.60] | 16.73 [16.59, 16.85] |
| A | S5 | 44.85 [42.28, 48.19] | 89.52 [85.99, 92.49] | 16.33 [16.17, 16.46] |
| A | oracle | 50.11 [47.01, 54.52] | 100.00 [100.00, 100.00] | 16.90 [16.76, 17.01] |
| B mean | S0 | 9.96 | 20.14 | 16.37 |
| B mean | S1 | 5.68 [4.56, 6.90] | 11.48 [9.07, 14.24] | 17.12 [16.85, 17.37] |
| B mean | S2 | 9.39 [7.98, 10.61] | 18.94 [15.70, 21.89] | 14.44 [14.00, 14.81] |
| B mean | S3 | 33.97 [31.65, 36.65] | 68.47 [63.21, 72.94] | 20.46 [20.09, 20.74] |
| B mean | S4 | 49.45 [46.44, 53.40] | 99.45 [98.49, 99.80] | 22.36 [22.17, 22.51] |
| B mean | S5 | 44.76 [42.23, 47.85] | 90.02 [87.06, 92.29] | 21.84 [21.64, 22.01] |
| B mean | oracle | 49.73 [46.70, 54.05] | 100.00 [100.00, 100.00] | 22.50 [22.32, 22.65] |

### Expected random review (separate CI estimand)

| Scenario | Recall | Precision | Mean selected disagreement |
| --- | --- | --- | --- |
| A | 9.94 [9.91, 9.96] | 19.93 [18.45, 21.32] | 12.28 [12.14, 12.39] |
| B mean | 9.94 [9.91, 9.96] | 20.10 [18.59, 21.49] | 16.36 [16.17, 16.51] |

### Reader-specific recall

| First reader | S4 [95% CI] | S5 [95% CI] |
| --- | --- | --- |
| Doctor 1 | 49.33 [46.26, 53.26] | 44.49 [41.91, 47.82] |
| Doctor 2 | 49.12 [46.06, 53.04] | 40.84 [38.42, 43.56] |
| Doctor 3 | 49.92 [46.75, 54.38] | 48.93 [45.90, 52.94] |

### Improvement over random selection

| Scenario | Strategy | Ratio vs simulated S0 | Gain (percentage points) | Ratio vs expected S0 [95% CI] |
| --- | --- | --- | --- | --- |
| A | S4 | 4.97× | +39.61 | 4.99 [4.67, 5.38] |
| A | S5 | 4.50× | +34.88 | 4.51 [4.25, 4.85] |
| B mean | S4 | 4.96× | +39.49 | 4.97 [4.68, 5.38] |
| B mean | S5 | 4.49× | +34.79 | 4.50 [4.25, 4.81] |

### Paired recall comparisons

| Scenario | Contrast | Difference (percentage points) | 95% CI | Holm p |
| --- | --- | --- | --- | --- |
| A | S4 − S1 | +43.42 | [39.96, 47.64] | 0.011994 |
| A | S4 − S2 | +44.49 | [41.09, 48.41] | 0.011994 |
| A | S5 − S1 | +38.68 | [35.81, 42.55] | 0.011994 |
| A | S5 − S2 | +39.76 | [36.80, 43.28] | 0.011994 |
| B mean | S4 − S1 | +43.77 | [40.46, 48.09] | 0.011994 |
| B mean | S4 − S2 | +40.06 | [36.73, 44.44] | 0.011994 |
| B mean | S5 − S1 | +39.08 | [36.30, 42.62] | 0.011994 |
| B mean | S5 − S2 | +35.36 | [32.56, 38.98] | 0.011994 |

## Hypothesis assessment

All 48 primary/complementary recall contrasts and 312 secondary contrasts have positive observed differences and reject at the within-family Holm-adjusted 0.05 threshold. All raw p-values are 1/2001 (approximately 0.000500); all adjusted p-values are 24/2001 (approximately 0.011994). The finite bootstrap resolution explains the shared p-values; effect sizes differ.

S4 and S5 exceed S0 and S2 at the H2 budgets of 5%, 10% and 20% in both scenarios. The paired S1/S2 tests support higher recall; ratios and intervals support practical improvement over expected random selection, without a separate Holm-adjusted test versus S0. H2 is supported within the evaluated dataset.

At 10% capacity, S4 captures approximately half of high-disagreement segments, with observed precision close to 99%, and is about five times as effective as random selection in recall. S5 is also effective but shows lower observed recall, especially with Doctor 2 as first reader. The observed S4/S5 ordering is descriptive; it is not a prespecified significance comparison. At 50% capacity, observed S4 recall reaches 100% in A and B. These findings do not establish clinical efficacy or cross-dataset generalization, and A/B differences do not establish a first-reader incremental effect.

## Verification and reproducibility

The formal run contains 2,520 fold-level rows, 630 metric/CI summaries, 360 paired comparisons and 180 relative-to-random results; all 2,000 draws are valid. All 21 budget-inference and handoff tests passed. The four input hashes match Alperen's point-estimate manifest. The 210 strategy/budget/rotation point-estimate combinations and all three metrics agree with the independent point-estimate preview. The archived bootstrap quantiles, paired p-values, Holm adjustments and ratio intervals were recalculated; synchronized B reader-mean draws agree with the mean of the three reader draws. These checks do not imply independent model retraining.

Code: [budget metrics](../../src/budget_metrics.py), [inference](../../src/mine_budget_inference.py), [handoff validation](../../src/mine_budget_handoff.py). [Shared strategy protocol](../stage7-alperen.md).

All budget and reader combinations, including complete precision, mean selected disagreement, CIs, paired differences and ratios, are available in the official result files: [budget summary](../../results/2026-12-17/mine-budget-analysis/budget_summary.csv), [fold metrics](../../results/2026-12-17/mine-budget-analysis/fold_metrics.csv), [paired comparisons](../../results/2026-12-17/mine-budget-analysis/paired_comparisons.csv), [relative to random](../../results/2026-12-17/mine-budget-analysis/relative_to_random.csv), [bootstrap draws](../../results/2026-12-17/mine-budget-analysis/bootstrap_draws.npz), [handoff validation](../../results/2026-12-17/mine-budget-analysis/handoff_validation.csv), [run record](../../results/2026-12-17/mine-budget-analysis/run.json).

**Status:** statistical analysis and official outputs completed and merged. Final Table 3 and Figure 3 confidence-band reconciliation is pending.

[Back to research overview](research-overview.md)
