# Scenario A — Signal-Based Disagreement Prediction

## Objective

Predict the sample SD of the three expert scores (`D_SD`) using only information available before expert scoring. Assess high-disagreement ranking and provide the primary signal-only models for review prioritization.

## Methods

Mine implemented and evaluated direct Ridge regression, Logistic Regression for `D_high`, and Ridge_Raters (three predicted reader scores, with their sample SD as disagreement). All use the [shared statistical protocol](statistical-methodology.md). Logistic probabilities are retained for calibration; `Ridge_Raters` supplies S5. No observed test expert scores are model inputs.

Mine's submissions cover all 15 outer folds: 45 model-fold results, 33,309 held-out prediction rows and 900 inner-search records. The integrated evaluation includes six model families plus the five [feasibility configurations](feasibility-analysis.md), for 11 configurations and 165 model-fold results.

## Results

Model-level estimates [95% CI]. The K0–K3 and M1 results are reported in the feasibility report rather than repeated here; the original consolidated Table 2 includes both sets.

| Model | MAE | RMSE | Spearman ρ | AP |
| --- | --- | --- | --- | --- |
| XGBoost | 0.4610 [0.4478, 0.4750] | 0.6363 [0.6086, 0.6635] | 0.9743 [0.9713, 0.9767] | 0.9505 [0.9386, 0.9601] |
| RF | 0.5867 [0.5675, 0.6078] | 0.8323 [0.7962, 0.8661] | 0.9576 [0.9533, 0.9616] | 0.9293 [0.9143, 0.9421] |
| CNN | 1.5085 [1.4596, 1.5738] | 2.0881 [2.0178, 2.1727] | 0.8411 [0.8309, 0.8505] | 0.8046 [0.7781, 0.8329] |
| Ridge | 1.0483 [1.0184, 1.0817] | 1.3589 [1.3150, 1.4027] | 0.8853 [0.8746, 0.8958] | 0.8367 [0.8115, 0.8649] |
| Logistic | N/A | N/A | N/A | 0.8641 [0.8409, 0.8899] |
| Ridge_Raters | 1.0494 [1.0198, 1.0824] | 1.3594 [1.3156, 1.4041] | 0.8854 [0.8747, 0.8958] | 0.8351 [0.8102, 0.8637] |

Logistic Brier score: **0.057984** (95% CI [0.052349, 0.063393]). This is a probability-error measure, not a complete calibration assessment.

## Interpretation

XGBoost and RF have the strongest observed predictive performance. Among Mine's models, Logistic gives the highest AP (0.8641). Direct Ridge and Ridge_Raters give similar observed performance, but similarity does not establish equivalence. The model table is descriptive; it does not by itself establish significant differences between model families.

The preselected direct XGBoost score (S4) and rater-based Ridge_Raters score (S5) are evaluated in the [budget experiment](budget-analysis.md). These results address disagreement, not clinical diagnosis.

## Reproducibility

Code: [linear models](../../src/mine_linear_models.py). Results: [Mine model outputs](../../results/2026-12-16/mine-linear-models/), [complete Scenario A Table 2](../../results/2026-12-16/alperen-stage7-report/A/table2.csv). See [integrated verification](integrated-statistical-review.md).

[Back to research overview](research-overview.md)
