# Feasibility and Control-Model Comparison (H1)


## Objective

Test whether signal-based direct disagreement prediction offers meaningful improvement over the explanation that disagreement is determined only by the predicted score level (H1). The project decision rule requires M1 to improve MAE and AP over K2, paired 95% CIs for both differences to exclude zero, and a practical AP gain of at least 0.05.

## Experimental design

Five configurations were evaluated under the shared grouped nested cross-validation design: 15 outer folds, 75 model-fold evaluations and 55,515 held-out prediction rows. See [statistical methodology](statistical-methodology.md).

| Model | Input and purpose |
| --- | --- |
| K0 | Constant training disagreement mean; baseline |
| K1 | Quality features only + XGBoost; signal-quality control |
| K2 | Signal-predicted `doctoravg` followed by quadratic regression; realistic score-level control |
| K3 | Observed `doctoravg` followed by quadratic regression; retrospective explanatory control only |
| M1 | All reviewed CTG features + XGBoost; direct `D_SD` prediction |

K2 fits its second-stage quadratic relationship using training and inner out-of-fold predictions. Actual test `doctoravg` is not a predictor for K2 or M1. K3 is not a deployable signal-only model.

## Results

Fold-mean estimates [95% group-bootstrap CI]; N/A denotes an undefined metric.

| Model | MAE | RMSE | Spearman ρ | AP |
| --- | --- | --- | --- | --- |
| K0 | 2.3353 [2.2637, 2.4268] | 3.0354 [2.9482, 3.1383] | N/A | 0.1993 [0.1845, 0.2132] |
| K1 | 1.4586 [1.4191, 1.5059] | 1.9013 [1.8470, 1.9661] | 0.7411 [0.7232, 0.7604] | 0.7112 [0.6801, 0.7488] |
| K2 | 2.0843 [2.0145, 2.1752] | 2.9045 [2.8076, 3.0209] | 0.3561 [0.3242, 0.3857] | 0.1997 [0.1867, 0.2205] |
| K3 | 2.1246 [2.0541, 2.2142] | 2.9244 [2.8229, 3.0400] | 0.3665 [0.3321, 0.3996] | 0.1889 [0.1763, 0.2101] |
| M1 | 0.4598 [0.4466, 0.4745] | 0.6368 [0.6072, 0.6661] | 0.9743 [0.9712, 0.9767] | 0.9512 [0.9393, 0.9607] |

### Paired comparison: M1 minus K2

| Metric | Difference | 95% CI | Valid draws |
| --- | --- | --- | --- |
| MAE | -1.624520 | [-1.711910, -1.557133] | 2,000/2,000 |
| AP | 0.751480 | [0.730897, 0.764861] | 2,000/2,000 |

MAE decreases by 77.94%; AP increases by 0.751480. Both difference intervals exclude zero, and the AP improvement exceeds the 0.05 criterion.

## Interpretation and decision

H1 is supported within the evaluated dataset. M1 improves both regression accuracy and high-disagreement ranking over the score-level control. K1 is informative but weaker than M1, so the quality-only control does not account for all predictive performance; this does not establish causation (H3).

The results meet the feasibility continuation criterion. Scenario A remains the primary experiment and Scenario B the complementary experiment. The unusually strong tree-based results motivate continued leakage checks. M1 and the later XGBoost configuration share a model family and should not be counted as independent evidence.

## Reproducibility

Code: [feasibility analysis](../../src/mine_feasibility.py). Results: [model summary](../../results/2026-12-16/mine-feasibility-full-grid/model_summary.csv), [paired comparison](../../results/2026-12-16/mine-feasibility-full-grid/paired_comparison.csv), [run record](../../results/2026-12-16/mine-feasibility-full-grid/run.json). The full-grid results, rather than a pilot, support the decision.

[Back to research overview](research-overview.md)
