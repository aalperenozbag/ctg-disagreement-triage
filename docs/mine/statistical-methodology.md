# Experimental and Statistical Methodology

## Objective and study design

Quantify expert disagreement in cardiotocography (CTG), predict disagreement from available information and assess second-opinion prioritization under limited review capacity. The study concerns expert disagreement, not fetal diagnosis or clinical risk prediction.

The dataset contains 3,701 segments from 1,357 source-record groups. The model input uses 90 reviewed CTG features. Source-record groups, not verified patient identifiers, are the units of grouping and statistical resampling.

| Scenario | Available predictors | Target |
| --- | --- | --- |
| A — primary | CTG signal features only (raw signals for CNN) | `D_SD`: sample SD of three expert scores (ddof = 1) |
| B — complementary | CTG features/signals and one known first-reader score | `D_B`: mean absolute difference between that score and the other two observed scores |

Scenario B is evaluated in three separate first-reader rotations. The other observed reader scores and the observed test `doctoravg` are excluded from predictors. `D_high` is a binary target defined using the corresponding training target's 80th percentile (including ties). Alternative targets and thresholds are described in the [sensitivity report](sensitivity-analysis.md).

## Evaluation protocol

- Shared nested group cross-validation: three repeats, five outer folds per repeat, three inner folds per outer training partition. Source-record groups are disjoint between training and evaluation partitions. Repeated held-out rows are not independent patients.
- Hyperparameter selection is based on inner validation only; preprocessing and any data-derived threshold, normalization or bias estimate are fitted using the corresponding training partition. Outer folds provide held-out evaluation.
- Ridge uses median imputation and standardization, with alpha in {0.01, 0.1, 1, 10} selected by mean inner MAE. Logistic uses the same training-only preprocessing and C = 1/alpha selected by mean inner AP. Ridge_Raters predicts individual expert scores and derives disagreement from them.
- Model families and feasibility controls use the same grouped outer partitions. The direct XGBoost budget strategy is predefined; outer-test performance must not be used to choose models retrospectively.

## Metrics and uncertainty

| Metric | Interpretation |
| --- | --- |
| MAE / RMSE | Mean absolute / root mean squared error in target-score units; lower is better |
| Spearman ρ | Rank association between predicted and observed continuous disagreement |
| Average precision (AP) | Ranking performance for `D_high`; PR-AUC reported as AP, not trapezoidal curve area |
| Brier score | Mean squared probability error for `D_high`; lower is better |
| Recall@k / Precision@k | Fraction of all high-disagreement records captured / fraction of selected records that are high-disagreement |
| Mean selected disagreement | Mean observed target of the reviewed records |

Constant-score Spearman and single-class AP are undefined; regression metrics do not apply to Logistic probabilities. Recall is undefined if a fold has no positives. Aggregate metrics equally across outer folds and, for B, average the three matched reader results without weighting by reader.

Percentile 95% confidence intervals (CI) use 2,000 source-group bootstrap draws, seed 42. Sample the 1,357 groups with replacement; all repeated observations of a sampled group receive its multiplicity. Use synchronized draws across paired models, strategies and B readers. At least 95% valid draws are required for reported intervals. Intervals are conditional on fitted held-out predictions and do not include full retraining uncertainty.

Budget-specific random-reference estimands, paired tests and Holm families are detailed in [Budget-Based Review Prioritization](budget-analysis.md).

## Implementation and reproducibility

Shared components: [evaluation metrics](../../src/evaluation_metrics.py), [group bootstrap](../../src/group_bootstrap.py), [model evaluation](../../src/mine_model_evaluation.py), [budget metrics](../../src/budget_metrics.py). Shared inputs: [fold assignments](../../results/folds.csv), [targets](../../results/targets.csv). The [integrated statistical review](integrated-statistical-review.md) records verification and limitations.

[Back to research overview](research-overview.md)
