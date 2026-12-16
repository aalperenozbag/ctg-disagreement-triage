# Scenario A: Paired Bootstrap Analysis and Reproducibility Validation

## 1. Objective

This analysis evaluates the performance differences between the
submitted Random Forest (RF) and Convolutional Neural Network (CNN)
models and the other Scenario A model families.

The analysis complements the official Table 2 results with paired
confidence intervals for between-model performance differences.

## 2. Evaluation Protocol

- Scenario: A (signal-only prediction)
- Dataset: 3,701 CTG segments
- Source-record groups: 1,357
- Outer cross-validation: 3 repeats of 5 grouped folds
- Inner cross-validation: 3 grouped folds
- Outer-test predictions per model: 11,103
- Models included: RF, CNN, Ridge, Ridge_Raters, Logistic, XGBoost
- Bootstrap repetitions: 2,000
- Bootstrap seed: 42
- Confidence level: 95%
- Resampling unit: source_record_group
- Interval method: percentile bootstrap
- Aggregation: equally weighted outer-fold means

All models were evaluated using the official held-out prediction
keys, source groups, fold assignments and target definitions.

The same source-group bootstrap draws were used across models,
preserving the paired structure of the comparisons and the
dependence between repeated observations.

The analysis uses fixed outer-test predictions. No model was
retrained during bootstrap evaluation.

## 3. Metrics and Comparison Direction

The evaluated metrics were:

- Mean absolute error (MAE)
- Root mean squared error (RMSE)
- Spearman rank correlation
- Average precision (AP)

Differences were calculated as candidate minus baseline.

Negative MAE and RMSE differences favor the candidate model.
Positive Spearman and AP differences favor the candidate model.

Logistic regression was compared using AP only because its
prediction target is the binary high-disagreement event rather
than continuous D_SD.

## 4. RF versus CNN

| Metric | RF - CNN | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| MAE | -0.921752 | -0.986542 | -0.874502 |
| RMSE | -1.255753 | -1.344175 | -1.186261 |
| Spearman | 0.116552 | 0.107839 | 0.125544 |
| AP | 0.124689 | 0.100492 | 0.145892 |

All four pointwise confidence intervals excluded zero and favored RF.

Under the evaluated experimental conditions, RF achieved
approximately 61.1% lower MAE and 60.1% lower RMSE than CNN.

## 5. RF versus Other Model Families

RF achieved favorable differences against Ridge and Ridge_Raters
for all four evaluated metrics.

RF also achieved higher AP than Logistic regression:

- AP difference: 0.065251
- 95% CI: [0.045034, 0.082785]

However, the direct Stage 7 XGBoost model outperformed RF across
all four metrics.

| Metric | RF - XGBoost | 95% CI lower | 95% CI upper |
|---|---:|---:|---:|
| MAE | 0.125728 | 0.113519 | 0.138699 |
| RMSE | 0.196024 | 0.176042 | 0.216021 |
| Spearman | -0.016676 | -0.019136 | -0.014138 |
| AP | -0.021147 | -0.028638 | -0.013675 |

Among the six selected model families, RF ranked second
for every applicable performance metric.

## 6. CNN versus Other Model Families

CNN achieved less favorable performance than Ridge,
Ridge_Raters and XGBoost across all four evaluated metrics.

CNN also achieved lower AP than Logistic regression:

- AP difference: -0.059439
- 95% CI: [-0.084520, -0.034322]

These findings indicate that the evaluated feature-based
approaches performed better than the evaluated raw-signal CNN
architecture under the current dataset and training protocol.

This result should not be generalized to all deep learning
architectures or other CTG datasets.

## 7. Overall Paired Bootstrap Results

The analysis included:

- 6 model families
- 9 selected model pairs
- 30 metric-specific comparisons
- 60,000 stored bootstrap difference values

All 30 comparisons produced 2,000 valid bootstrap draws.

All 30 pointwise 95% confidence intervals excluded zero.

These are selected comparisons involving RF or CNN rather
than an exhaustive comparison of every available model pair.

No multiple-comparison adjustment was applied.

## 8. Independent Statistical Validation

The submitted Mine linear-model confidence intervals were
independently reproduced in the local Python 3.11 environment.

All 10 reported confidence intervals were reproduced within
the specified numerical tolerance.

The maximum observed numerical difference was approximately
4.44e-16.

Nine applicable intervals were additionally reproduced using
the common Stage 7 bootstrap implementation.

The Logistic Brier interval was validated separately because
Brier is not included in the Stage 7 Table 2 bootstrap metrics.

## 9. Numerical Runtime Warning Investigation

Runtime warnings were observed during matrix multiplication
in the original weighted-mean bootstrap implementation.

The weighted-mean calculation was compared against an
alternative element-wise weighted summation implementation.

The diagnostic included:

- 2 models: RF and CNN
- 15 outer folds per model
- 2 error metrics: MAE and MSE
- 60 numerical equivalence checks
- 180 runtime warnings
- Maximum numerical difference: approximately 1.51e-14

All tested outputs were finite and numerically equivalent
within the specified tolerance.

The precise cause of the warnings was not established.

The findings support numerical agreement for the tested
operations but do not establish that every possible matrix
multiplication warning is harmless.

No shared implementation was modified and no warnings were
suppressed in the production analysis.

## 10. Official Table 2 Reproducibility

The official Scenario A report was independently regenerated
using the Stage 7 --turn3 option after merging PR #20.

Validation was performed against main commit:

5e270fff9969d83b61be75e56a0f11faf9f83e7c

All official input checksum checks passed.

The regenerated report included 11 model entries and
165 model-fold metric rows.

| File | Shape | Maximum numerical difference |
|---|---|---:|
| table2.csv | 11 x 23 | 0.0 |
| validated_metrics.csv | 165 x 7 | 0.0 |
| brier.csv | 15 x 3 | 0.0 |
| reliability.csv | 10 x 4 | 0.0 |
| probability.csv.gz | 11103 x 10 | 0.0 |
| budget_inputs.csv.gz | 11103 x 28 | 0.0 |
| m1_reproduction_differences.csv | 15 x 4 | 0.0 |

All seven compared numerical files passed validation.

The shared floor-based budget implementation was included
in the regenerated Scenario A report.

The complete automated test suite passed:

108 tests, 0 failures, 0 errors.

This validation establishes reproducibility of the compared
report calculations from saved predictions. It does not
establish equivalence of independently retrained models.

## 11. Figures

### 11.1 MAE

![Paired MAE differences](paired_bootstrap_mae.png)

### 11.2 RMSE

![Paired RMSE differences](paired_bootstrap_rmse.png)

### 11.3 Spearman correlation

![Paired Spearman differences](paired_bootstrap_spearman.png)

### 11.4 Average precision

![Paired AP differences](paired_bootstrap_ap.png)

## 12. Reproduction Commands

Run from the repository root:

    python -u -m src.analyze_scenario_a_paired_bootstrap
    python -u -m src.visualize_scenario_a_paired_bootstrap

The scripts use existing held-out predictions and do not
perform model training.

## 13. Output Artifacts

- [Confidence intervals](paired_bootstrap_confidence_intervals.csv)
- [Bootstrap draws](paired_bootstrap_draws.csv.gz)
- [Analysis manifest](paired_bootstrap_manifest.json)
- [MAE figure](paired_bootstrap_mae.png)
- [RMSE figure](paired_bootstrap_rmse.png)
- [Spearman figure](paired_bootstrap_spearman.png)
- [AP figure](paired_bootstrap_ap.png)

The manifest records the analysis configuration, software
versions, input checksums, implementation checksums and
numerical output checksums.

## 14. Limitations

- The confidence intervals are conditional on the saved
  outer-test predictions.
- Model-training variability is not captured by this analysis.
- The intervals are pointwise and are not adjusted for
  multiple comparisons.
- The dataset contains ratings from three experts.
- External dataset validation is unavailable.
- Source-record groups are not independently verified
  patient identifiers.
- The evaluated CNN architecture does not represent all
  possible deep learning approaches.
- Team confirmation of the CNN maximum epoch configuration
  remains an open methodological item.
- CPU/MPS numerical equivalence has not been established.
- The precise cause of the matrix multiplication warnings
  remains unresolved.
- The results concern expert-disagreement prediction and
  do not establish clinical diagnostic validity.

## 15. Conclusion

The paired source-group bootstrap analysis supports the
observed performance advantage of RF over CNN and the
evaluated linear models within Scenario A.

The direct Stage 7 XGBoost model achieved more favorable
performance than RF across all four evaluated metrics.

The official Scenario A Table 2 numerical results were
independently reproduced without observed numerical
differences in the seven compared files.

The findings provide additional statistical and
reproducibility evidence for the Scenario A experiments.

Scenario B experiments are outside the scope of this report.
