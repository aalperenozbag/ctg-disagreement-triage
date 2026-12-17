# Mine — Week 2 (14–18 December 2026)

Working report through Turn 4; extend this document after Turns 5–7.

## Methods draft

The study investigates expert disagreement, not fetal diagnosis. The dataset contains 3,701 segments from 1,357 source-record groups. The group identifier is not a verified patient identifier. Scenario A predicts the sample standard deviation of three expert scores (D_SD) using reviewed CTG features only. Scenario B predicts the mean absolute difference between the first reader's observed score and the other two scores (D_B). Each expert serves as first reader in a separate rotation. Only the first reader's score is appended to the signal features; other observed scores are targets, never predictors.

All models use the shared three-repeat, five-fold outer group partition and three inner group folds. Median imputation and standardization are fitted within training partitions. Ridge alpha and logistic inverse regularization (C = 1/alpha) are selected from alpha = 0.01, 0.1, 1, 10 using mean inner MAE or average precision, respectively. The binary target is defined by the training 80th percentile (ties included), separately for each inner or outer partition and reader. In A, the rater-specific strategy S5 is the sample standard deviation of three predicted scores. In B, S5 is the mean absolute difference of two predicted scores from the known first score. Raw predictions are retained without clipping.

Regression performance is measured using MAE, RMSE and Spearman correlation; ranking performance uses average precision (AP). Logistic probabilities are retained for calibration and Brier score. Metrics are averaged equally across outer folds; B reader means are computed within fold. Percentile confidence intervals use 2,000 source-group bootstrap draws with seed 42, preserving repeated observations and using common draws across readers. These intervals are conditional on the fitted outer predictions, not estimates of retraining or external-validation uncertainty.

## Turns 1–2: shared metrics and feasibility

Implemented shared metrics and paired group bootstrap; validated preliminary and full-grid feasibility and prepared linear-model pilots. Full-grid M1 minus K2 MAE = -1.624520 (95% CI -1.711910 to -1.557133); AP difference = 0.751480 (0.730897 to 0.764861). The team elected Scenario A as primary and B as complementary. No instructor approval is claimed. High M1 performance warrants continued leakage review.

## Turn 3: Scenario A

Completed 15 outer folds for Ridge, Logistic and Ridge_Raters, with 33,309 predictions and 900 inner search records. Local AP: 0.836672, 0.864077 and 0.835103, respectively. Local logistic Brier score: 0.057984. Implemented deterministic budget metrics. All 104 tests passed in the local run.

## Turn 4: Scenario B and sensitivity preparation

Based on main snapshot 1c84dcd (after the official Scenario A Table 2 and shared floor-budget update). Completed 45 reader-fold combinations, 135 model-fold metrics, 99,927 predictions and 2,160 inner search records. Reader-mean AP: Ridge 0.844931, Logistic 0.885017, Ridge_Raters 0.844982. Reader-mean MAE: Ridge 1.283559, Ridge_Raters 1.282723. Logistic Brier: 0.051722. These are reference-run results (Python 3.13.5, scikit-learn 1.8.0); reproduce locally before final submission. All 120 tests passed in the reference environment (108 existing and 12 new). Saved predictions and search records were reloaded with round-trip float precision and validated against shared fold/reader keys. All three official Mine rotations were accepted by the shared read_models and budget_inputs functions with the existing XGBoost predictions; S5 matched and all 270 B S0 fold-budget totals matched the shared floor helper. This was an interface check, not the formal budget experiment. A and B have different outcomes, so AP differences do not establish incremental benefit of the first score.

Prepared D_SD, D_range and D_adj for each of 15 outer and 45 inner partitions. Doctor bias is the training mean of each doctor's score minus the row mean. Subtract these training biases from scores in both partitions, then compute sample SD. Thresholds at the 70th, 80th and 90th training percentiles support the upper 30%, 20% and 10% sensitivity analyses. The canonical D_SD and D_range CSV targets are preserved after checking against raw scores to prevent floating-point ties from changing labels. The 540 diagnostic rows show outer-fold mean D_SD 12.284893 and D_adj 2.443559 (80.11% reduction). This is target preparation, not evidence of predictive performance for H4. Full H4 and sensitivity model experiments remain for Turn 6.

## Integration decisions and limitations

- The shared stage7 random-selection helper now calls budget_to_k (floor with a minimum of one). Stable score ties use ascending sequence_id. The official budget experiments still require the integrated A/B strategy scores.
- Scenario B threshold and S5 definitions follow the team's proposed protocol. Agree on B S1/S2 before formal budget comparisons.
- In B, 88 predicted doctor3 scores exceed 100 across the first-reader doctor1 and doctor2 rotations. Unbounded Ridge outputs are retained; report this limitation rather than retrospectively clipping predictions.
- Single-center, three-reader dataset; no clinical outcome validation or external validation. The study cannot establish diagnostic accuracy or causal effects.

### Local validation

- All 120 unit tests passed in 14.242 seconds.
- All 45 Scenario B reader-fold combinations and 540 sensitivity diagnostics were successfully reproduced.
- Local reader-mean AP: Ridge 0.844931, Logistic 0.885015, Ridge_Raters 0.844982.
- Logistic Brier score: 0.051723.
- Local results are used for the official submission.

### Pending tasks

- Turn 4 PR and shared integration.
- Ceyda’s official Scenario B RF/CNN outputs.
- Alperen’s consolidated Scenario B Table 2, coverage report and strategy input handoff.
- Final team statistical review after integration.
