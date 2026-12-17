
# Mine — Week 2

**Last updated:** 17 December 2026

## 1. Research Objective

This study investigates expert disagreement in cardiotocography
(CTG) recordings and the prioritization of recordings for
second-opinion review. It addresses disagreement prediction,
not fetal diagnosis.

The dataset contains 3,701 segments from 1,357 source-record
groups.

- **Scenario A (primary):** Predict the sample standard
  deviation of three expert scores (D_SD) from 90 reviewed
  CTG features.
- **Scenario B (complementary):** Predict the mean absolute
  difference (D_B) between the known first-reader score and
  the other two expert scores. Each doctor serves as first
  reader in a separate rotation. Only the known first-reader
  score is added to the CTG features; the other observed
  scores are not predictors.

## 2. Experimental and Statistical Methodology

All experiments use the shared nested group cross-validation
design: three repeats of five outer folds and three inner
folds per outer training partition.

Source-record groups are disjoint between the respective
training and evaluation partitions. Model selection uses
inner validation only.

For Ridge and Logistic Regression, median imputation and
standardization are fitted within training partitions.

Ridge alpha is selected from 0.01, 0.1, 1 and 10 by mean
inner MAE; Logistic Regression uses C = 1/alpha and selects
by mean inner average precision (AP).

High disagreement (D_high) is defined by the training
80th percentile of the relevant target, including ties,
separately for each fold and reader where applicable.

The shared evaluation implementation provides MAE, RMSE,
Spearman correlation, AP and Brier score, together with
prediction alignment and paired source-group bootstrap
procedures.

AP is calculated as average precision, not trapezoidal
PR-curve area. Constant-score Spearman and single-class
AP are treated as undefined.

Metrics are averaged equally across outer folds.
Scenario B also reports the unweighted reader mean.

Percentile 95% confidence intervals use 2,000 source-group
bootstrap draws with seed 42, preserving repeated observations
and using common group multiplicities across readers and
paired comparisons.

These intervals are conditional on fitted held-out predictions
and do not capture full retraining uncertainty.

Implementation:

- `src/evaluation_metrics.py`
- `src/group_bootstrap.py`
- `src/mine_model_evaluation.py`

## 3. Feasibility Analysis

The full-grid experiment evaluated five configurations
over 15 outer folds, producing 55,515 held-out prediction
rows.

| Model | Description |
|---|---|
| K0 | Constant training disagreement mean |
| K1 | Quality-feature-based XGBoost prediction |
| K2 | Predicted doctoravg followed by quadratic regression |
| K3 | Observed doctoravg oracle control |
| M1 | Direct disagreement prediction using CTG features and XGBoost |

K2 uses training data and inner out-of-fold predictions
to fit the quadratic regression.

K3 is an explanatory reference rather than a deployable
signal-only model.

The model-level results are included in the consolidated
Scenario A table below.

### Paired M1 versus K2 Comparison

| Metric | M1 minus K2 | 95% CI |
|---|---:|---|
| MAE | -1.624520 | [-1.711910, -1.557133] |
| AP | 0.751480 | [0.730897, 0.764861] |

All 2,000 paired bootstrap draws were valid.

M1 reduces MAE by approximately 77.94% relative to K2.
Both difference intervals exclude zero, and the practical
AP improvement criterion is satisfied.

This supports the feasibility of direct disagreement
prediction and the team's choice of Scenario A as primary
and Scenario B as complementary.

The unusually strong observed performance warrants
continued leakage assessment.

Implementation: `src/mine_feasibility.py`.

Results: `results/2026-12-16/mine-feasibility-full-grid/`.

## 4. Scenario A — Model Performance

Mine completed Ridge, Logistic Regression and Ridge_Raters
across all 15 outer folds.

Experiment coverage:

- 45 model-fold results.
- 33,309 held-out prediction rows.
- 900 inner search records.

Ridge predicts D_SD directly. Logistic predicts D_high
probability. Ridge_Raters predicts the three doctor scores
and calculates their sample standard deviation as S5.

Logistic probabilities are retained for calibration.

### Consolidated Table 2 — Scenario A

Each cell reports the fold-mean estimate [95% bootstrap CI],
rounded to four decimal places.

N/A denotes an undefined or inapplicable metric.

| Model | MAE | RMSE | Spearman | AP |
|---|---|---|---|---|
| K0 | 2.3353 [2.2637, 2.4268] | 3.0354 [2.9482, 3.1383] | N/A | 0.1993 [0.1845, 0.2132] |
| K1 | 1.4586 [1.4191, 1.5059] | 1.9013 [1.8470, 1.9661] | 0.7411 [0.7232, 0.7604] | 0.7112 [0.6801, 0.7488] |
| K2 | 2.0843 [2.0145, 2.1752] | 2.9045 [2.8076, 3.0209] | 0.3561 [0.3242, 0.3857] | 0.1997 [0.1867, 0.2205] |
| K3 | 2.1246 [2.0541, 2.2142] | 2.9244 [2.8229, 3.0400] | 0.3665 [0.3321, 0.3996] | 0.1889 [0.1763, 0.2101] |
| M1 | 0.4598 [0.4466, 0.4745] | 0.6368 [0.6072, 0.6661] | 0.9743 [0.9712, 0.9767] | 0.9512 [0.9393, 0.9607] |
| XGBoost | 0.4610 [0.4478, 0.4750] | 0.6363 [0.6086, 0.6635] | 0.9743 [0.9713, 0.9767] | 0.9505 [0.9386, 0.9601] |
| RF | 0.5867 [0.5675, 0.6078] | 0.8323 [0.7962, 0.8661] | 0.9576 [0.9533, 0.9616] | 0.9293 [0.9143, 0.9421] |
| CNN | 1.5085 [1.4596, 1.5738] | 2.0881 [2.0178, 2.1727] | 0.8411 [0.8309, 0.8505] | 0.8046 [0.7781, 0.8329] |
| Ridge | 1.0483 [1.0184, 1.0817] | 1.3589 [1.3150, 1.4027] | 0.8853 [0.8746, 0.8958] | 0.8367 [0.8115, 0.8649] |
| Logistic | N/A | N/A | N/A | 0.8641 [0.8409, 0.8899] |
| Ridge_Raters | 1.0494 [1.0198, 1.0824] | 1.3594 [1.3156, 1.4041] | 0.8854 [0.8747, 0.8958] | 0.8351 [0.8102, 0.8637] |

Logistic Brier score: **0.057984**
(95% CI [0.052349, 0.063393]).

### Statistical Interpretation

The integrated table covers 11 configurations and
165 model-fold results.

The direct XGBoost configurations and Random Forest
have the strongest observed performance.

M1 and the subsequent XGBoost run share a model family
and are not independent evidence. The recorded thread-count
difference contributed to different fitted configurations.

Among Mine's models, Logistic achieves the highest AP,
while the two Ridge variants have similar point estimates.

Similar point estimates do not establish statistical
equivalence, and model rankings alone do not establish
statistically significant superiority.

Implementation: `src/mine_linear_models.py`.

Results:

- `results/2026-12-16/mine-linear-models/`
- `results/2026-12-16/alperen-stage7-report/A/table2.csv`

## 5. Scenario B — Model Performance and Integrated Review

Mine completed all three reader rotations for Ridge,
Logistic and Ridge_Raters.

Experiment coverage:

- 45 reader-fold combinations.
- 135 model-fold results.
- 99,927 held-out prediction rows.
- 2,160 inner search records.

Ridge predicts D_B directly. Logistic predicts the
reader-specific D_high.

S5 is the mean absolute distance between the two predicted
unknown doctor scores and the known first-reader score.

### Integrated Statistical Verification

The integrated review covered:

- Six model families.
- 18 model-reader combinations.
- 199,854 held-out prediction rows.
- 270 model-fold results.

Prediction keys, source-group separation, reader-specific
targets, training-derived labels and input checksums
were checked.

Independently recalculated MAE, RMSE, Spearman, AP and
synchronized reader-mean bootstrap intervals matched
the official results.

These checks validate the submitted predictions and
statistical calculations, rather than independent
model retraining.

### Consolidated Table 2 — Scenario B (Reader Mean)

| Model | MAE | RMSE | Spearman | AP |
|---|---|---|---|---|
| XGBoost | 0.4575 [0.4420, 0.4749] | 0.6956 [0.6579, 0.7320] | 0.9845 [0.9824, 0.9861] | 0.9672 [0.9597, 0.9738] |
| RF | 0.5481 [0.5259, 0.5740] | 0.8841 [0.8317, 0.9352] | 0.9769 [0.9735, 0.9796] | 0.9551 [0.9452, 0.9638] |
| Logistic | N/A | N/A | N/A | 0.8850 [0.8647, 0.9047] |
| Ridge | 1.2836 [1.2494, 1.3236] | 1.6937 [1.6426, 1.7463] | 0.8935 [0.8840, 0.9027] | 0.8449 [0.8232, 0.8680] |
| Ridge_Raters | 1.2827 [1.2486, 1.3220] | 1.6951 [1.6440, 1.7470] | 0.8937 [0.8842, 0.9029] | 0.8450 [0.8233, 0.8679] |
| CNN | 2.0173 [1.9594, 2.0936] | 2.7193 [2.6379, 2.8162] | 0.8328 [0.8233, 0.8414] | 0.8002 [0.7773, 0.8273] |

### Reader-Specific AP [95% CI]

| Model | Doctor 1 | Doctor 2 | Doctor 3 |
|---|---|---|---|
| XGBoost | 0.9635 [0.9545, 0.9715] | 0.9540 [0.9433, 0.9633] | 0.9842 [0.9784, 0.9891] |
| RF | 0.9514 [0.9402, 0.9609] | 0.9381 [0.9234, 0.9507] | 0.9758 [0.9684, 0.9823] |
| Logistic | 0.8896 [0.8672, 0.9128] | 0.8235 [0.7951, 0.8517] | 0.9419 [0.9268, 0.9554] |
| Ridge | 0.8404 [0.8158, 0.8682] | 0.7597 [0.7280, 0.7929] | 0.9347 [0.9190, 0.9492] |
| Ridge_Raters | 0.8409 [0.8165, 0.8684] | 0.7595 [0.7279, 0.7928] | 0.9346 [0.9185, 0.9492] |
| CNN | 0.8030 [0.7760, 0.8320] | 0.7022 [0.6712, 0.7376] | 0.8954 [0.8767, 0.9149] |

### Logistic Brier Scores

| Reader | Brier Score |
|---|---:|
| Doctor 1 | 0.050625 |
| Doctor 2 | 0.069412 |
| Doctor 3 | 0.035131 |
| Reader mean | 0.051723 |

### Statistical Interpretation

XGBoost has the best observed MAE, RMSE, Spearman
and AP, followed by Random Forest.

Logistic has higher observed AP than both Ridge variants,
and CNN has the lowest observed AP.

Doctor 2 has the lowest AP and Doctor 3 the highest
across all six model families.

These findings demonstrate reader-dependent observed
performance, not causal effects or statistically
established model superiority.

Scenario A and B use different targets. Their error
and AP values cannot establish the incremental benefit
of adding a first-reader score.

Calibration assessment also requires reliability analysis,
not the Brier score alone.

Implementation: `src/mine_scenario_b.py`.

Results:

- `results/2026-12-16/mine-scenario-b/`
- `results/2026-12-16/alperen-stage7-report/B-reader-mean.csv`

Complete reader-specific regression metrics and intervals
are retained in the three B-doctorN/table2.csv files
under the integrated report directory.

## 6. Bias Correction and Sensitivity Analysis

For H4, doctor-specific bias is estimated within each
training partition as the mean of the doctor's score
minus doctoravg.

These training biases are subtracted from both training
and evaluation scores before calculating the corrected
sample standard deviation (D_adj).

No evaluation scores are used to estimate bias.

### Preliminary Target Diagnostics

| Target | Outer Training Mean | Outer Evaluation Mean |
|---|---:|---:|
| D_SD | 12.292594 | 12.284893 |
| D_adj | 2.436618 | 2.443559 |
| D_range | 24.556033 | 24.540566 |

The 540 diagnostic records cover 15 outer and 45 inner
partitions, three targets and three thresholds.

Bias correction reduces mean outer evaluation disagreement
by **80.11%**.

This is a descriptive reduction in the disagreement measure,
not a variance decomposition or evidence that the residual
disagreement is predictable.

### Sensitivity Analysis Preparation

The sensitivity infrastructure preserves the canonical
D_SD and D_range targets.

D_range represents the difference between the maximum
and minimum expert scores.

Training-only classification thresholds:

| High-Disagreement Definition | Training Percentile |
|---|---:|
| Upper 10% | 90th |
| Upper 20% (primary) | 80th |
| Upper 30% | 70th |

Threshold ties are included.

Full H4 model evaluation and sensitivity experiments
remain pending.

Implementation: `src/mine_sensitivity.py`.

Results:

`results/2026-12-16/mine-sensitivity/target_diagnostics.csv`

## 7. Budget-Based Review Prioritization

The shared budget evaluation uses 5%, 10%, 15%, 20%,
30% and 50% review capacities.

Within each test fold:

`k = max(1, floor(N * budget_percent / 100))`

The minimum-one rule does not alter the floor for
the current fold sizes.

Scores are sorted descending, with ascending sequence_id
for ties.

### Ranking Strategies

| Strategy | Definition |
|---|---|
| S0 | Random selection, averaged over 1,000 permutations per fold |
| S1 | Negative absolute distance of predicted doctoravg from the chosen center |
| S2 | Sample variance of five XGBoost doctoravg predictions |
| S3 | Mean raw missing percentage over FHR and UA (signal-quality control) |
| S4 | Preselected direct XGBoost disagreement score |
| S5 | Disagreement derived from rater-specific predictions |
| Oracle | Observed disagreement, retrospective reference only |

The shared budget infrastructure was checked through:

- 360 S0 fold-budget totals.
- 2,160 deterministic ranking checks.
- S5 prediction consistency.
- Logistic probability consistency.

These are infrastructure validations, not formal
budget experiment results.

### S1 Center and Scenario B Strategy Definitions

The current S1 scores use a fixed center of 50.

However, outer training-fold doctoravg medians range
from 74.000 to 74.233.

At a 10% budget, the fixed-50 and training-median rules
produce disjoint selected sets in all 60 audited
scenario/reader-fold combinations.

The recommended correction, consistent with the
guideline's training-median option, is:

`S1 = -abs(predicted_doctoravg - training_median)`

The median must be fitted only on the corresponding
outer training data.

Affected scores and rankings must be regenerated
before formal comparisons.

The existing B S1/S2 ensemble includes the known
first-reader score as a predictor.

The final definitions must be confirmed, and the
other two observed scores must remain excluded.

The center correction itself requires no model
retraining and does not change Table 2.

### Formal Statistical Analysis (Pending)

Evaluate the following for all strategies and budgets:

- Recall@k.
- Precision@k.
- Mean observed disagreement among selected records.
- 95% source-group bootstrap confidence intervals.

Use 2,000 paired source-group bootstrap draws,
recomputing budget capacity and rankings with group
multiplicities within each draw.

Compare S4/S5 against S1/S2 with Holm multiple-comparison
correction and quantify improvement over S0, including
at the 10% budget.

Report Scenario A and each Scenario B rotation,
then validate Table 3 and the budget figures.

No budget efficacy claim is made before the finalized
strategy inputs are evaluated.

Implementation: `src/budget_metrics.py`.

Strategy protocol: `docs/stage7-alperen.md`.

## 8. Reproducibility and Validation

### CNN Training Configuration

| Scenario | Inner Runs | Best Epoch Range | Latest Stopping Epoch |
|---|---:|---|---:|
| A | 45 | 14–75 | 90 |
| B — Doctor 1 | 45 | 8–54 | 69 |
| B — Doctor 2 | 45 | 21–84 | 99 |
| B — Doctor 3 | 45 | 19–67 | 82 |

All 180 inner runs stopped 15 epochs after their
recorded best epoch. None reached the 100-epoch limit.

The existing maximum of 100 epochs and patience of 15
are therefore supported for these experiments.

This recommendation does not establish a universally
optimal epoch count or imply formal instructor approval.

Increasing the cap alone does not justify retraining
these completed runs.

### CPU/MPS Reproducibility

CNN training used MPS.

CPU/MPS forward evaluation passed the tested criteria,
but gradient and parameter-update comparisons did not
meet all proposed equivalence criteria.

Cross-device training equivalence remains unestablished.

A controlled single-outer-fold comparison is recommended
as preliminary evidence, not an equivalence proof.

### Statistical and Technical Verification

Mine's independent Scenario B and sensitivity results
were reproduced locally.

Official local Logistic values are retained because
small numerical differences were observed across
software environments.

Relevant statistical, target and integration tests passed.

All 11 affected CNN channel-ablation tests also passed
after local data preparation, including all 12 nested
CV ablation conditions and resume-equivalence checks.

The integrated result review is based on the supplied
main snapshot `97970c7` and the official saved predictions.

The CNN device review is documented in
`docs/ceyda-turn4-methodology.md`.

## 9. Study Limitations

- Single-center dataset with three expert readers;
  no external validation or clinical outcome validation.
- Source-record groups are not verified patient identifiers.
- STV estimation from 1 Hz signals is approximate.
- Disagreement and review prioritization are not equivalent
  to clinical risk or diagnostic accuracy.
- Bootstrap intervals are conditional on the fitted predictions.
- Descriptive model comparisons do not establish causal
  effects or statistical superiority.
- Scenario A and B target definitions differ, limiting
  direct cross-scenario comparisons.
- High tree-based model performance requires continued
  leakage assessment despite the successful partition
  and target consistency checks.
- Unbounded Ridge outputs are retained: 88 predicted
  doctor3 scores exceed 100 in the doctor1 and doctor2
  first-reader rotations. Retrospective clipping would
  change the evaluation protocol.
- Exact cross-environment and CPU/MPS training
  reproducibility has not been established.

## 10. Current Status and Remaining Work

| Work | Status |
|---|---|
| Shared statistical methodology and feasibility | Completed |
| Scenario A/B models and integrated statistical review | Completed |
| H4 and sensitivity target preparation | Completed |
| Budget point-metric and ranking infrastructure | Validated |
| CNN epoch review and affected-module validation | Completed |
| Final S1/S2 definitions and regenerated strategy inputs | Pending |
| Formal budget evaluation, paired inference and Table 3 | Pending |
| H4 model evaluation and sensitivity experiments | Pending |
| CPU/MPS preliminary comparison | Pending |
| Final manuscript and TRIPOD+AI reporting | Pending |

The completed statistical review can be submitted
independently of the pending strategy-score correction.

Formal budget analysis requires the corrected A/B inputs.

The remaining H4 and sensitivity experiments must use
a predefined model-selection rule or inner-validation
performance, never retrospective outer-test selection.

### Current Conclusion

The current evidence supports the feasibility of direct
disagreement prediction.

Tree-based models show the strongest observed predictive
performance, Logistic achieves the highest AP among Mine's
models, and preliminary bias correction substantially
reduces measured disagreement.

Whether these findings translate into effective
limited-budget review prioritization and robust performance
under alternative disagreement definitions remains
to be evaluated.
