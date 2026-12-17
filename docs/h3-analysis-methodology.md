# H3 Analysis Methodology and Infrastructure

## 1. Purpose and implementation status

The H3 analysis investigates the association between
FHR signal missingness, expert disagreement, and
held-out model prediction errors.

This document describes the analysis infrastructure
implemented during Turn 4. Final hypothesis testing
and scientific interpretation are reserved for Turn 6.

Infrastructure validation does not constitute evidence
for accepting or rejecting H3.

## 2. Dataset and input integrity

The analysis uses the official project dataset:

- 3,701 CTG segments.
- 1,357 source record groups.
- 1,024 samples per signal channel.
- Three repeated outer cross-validation partitions.
- Five outer folds per repeat.
- 55,515 fold assignment rows.
- 11,103 held-out predictions per experiment.

The original workbook, feature table, target table,
fold assignments, and configuration are validated
against the official input checksums.

Source record groups are used as dependence units.
They must not be interpreted as verified patient IDs.

## 3. Analysis variables

The primary signal-quality variable is the raw FHR
missingness ratio, calculated before interpolation.

The missingness ratio is bounded between zero and one.

Official disagreement targets are:

- Scenario A: D_SD.
- Scenario B, doctor1: D_B_doctor1.
- Scenario B, doctor2: D_B_doctor2.
- Scenario B, doctor3: D_B_doctor3.

Scenario A and Scenario B are analyzed separately.

The three Scenario B reader rotations are retained
as distinct experimental conditions.

## 4. Missingness stratification

Missingness groups are defined using the empirical
one-third and two-thirds quantiles with linear
interpolation.

Group assignment rules:

- Low: missingness <= lower threshold.
- Medium: lower threshold < missingness <= upper threshold.
- High: missingness > upper threshold.

Identical missingness values receive identical group
assignments under the same thresholds.

Ties may produce unequal group sizes.

### 4.1 Full-dataset descriptive stratification

Thresholds are calculated from all segment-level
missingness values.

This scope is explicitly labeled:

    full_dataset_descriptive

The descriptive thresholds are:

- Lower threshold: 23 / 1024.
- Upper threshold: 61 / 1024.

The resulting segment counts are:

| Group | Segments |
|---|---:|
| Low | 1264 |
| Medium | 1221 |
| High | 1216 |
| Total | 3701 |

These thresholds are used for descriptive association
analysis, not for model fitting or prospective
classification of unseen segments.

### 4.2 Outer-training-only stratification

A separate pair of thresholds is estimated from the
training partition of each outer fold.

The fitted thresholds are applied to the corresponding
held-out segments without using held-out observations
to estimate the thresholds.

This scope is explicitly labeled:

    outer_train_only

The infrastructure produces 15 threshold sets and
11,103 held-out group assignments.

Across the three repeats, 47 segments change
missingness group membership.

The training-only analysis is a separate sensitivity
analysis and is not interchangeable with the
full-dataset descriptive analysis.

## 5. Held-out prediction validation

Each continuous prediction experiment must satisfy:

- Exactly 11,103 held-out prediction rows.
- Exactly 3,701 unique segment identifiers.
- Exactly 1,357 source record groups.
- Three held-out predictions per segment.
- No duplicate segment-repeat combinations.
- Correct scenario, reader, model, and target metadata.
- Agreement with official fold assignments.
- Agreement with official target values.
- Finite prediction and target values.

Classification-only Logistic predictions are excluded
from continuous disagreement-error analysis.

The final model roster must be fixed before the
scientific H3 analysis is performed.

## 6. Prediction error definitions

For held-out prediction j of segment i:

    signed_error = y_pred - y_true
    absolute_error = abs(y_pred - y_true)
    squared_error = (y_pred - y_true)^2

Positive signed errors indicate overprediction.
Negative signed errors indicate underprediction.

For descriptive stratification, the three repeated
held-out predictions are aggregated per segment.

Segment-level outcomes include:

- Mean prediction.
- Mean signed error.
- Segment MAE.
- Segment MSE.
- Segment RMSE.
- Prediction count.
- Repeat count.

Segment RMSE is the square root of segment MSE.

The primary proposed prediction-error outcome for
H3 is segment MAE.

## 7. Repeated predictions and weighting

Repeated predictions of the same segment must not
be treated as independent observations.

For descriptive stratification, each segment
contributes one aggregated observation.

For training-only stratification, aggregation is
performed separately for each segment-stratum pair.

A segment may therefore contribute to multiple strata
when its assignment changes across repeats.

Prediction counts are preserved during aggregation.

Training-only group means use prediction-count
weighting to recover the pooled held-out prediction
estimand.

This estimand is distinct from the official
equal-fold model performance summary.

## 8. Descriptive statistical analysis

The infrastructure supports group-level summaries
including:

- Number of segments.
- Number of source record groups.
- Mean and standard deviation.
- Median and interquartile range.
- First and third quartiles.

The Kruskal-Wallis test evaluates differences across
the Low, Medium, and High missingness groups.

The associated epsilon-squared effect size is:

    epsilon_squared = max(0, (H - k + 1) / (n - k))

The implementation bounds this estimate to [0, 1].

Spearman rank correlation evaluates monotonic
association between continuous FHR missingness
and the outcome.

These segment-level tests are exploratory because
they do not directly adjust for dependence within
source record groups.

Undefined tests are explicitly retained rather
than silently removed or assigned valid statistics.

## 9. Multiple hypothesis testing

The infrastructure implements the Benjamini-Hochberg
false discovery rate adjustment.

Proposed hypothesis families are separated by:

- Scenario A true disagreement.
- Scenario B true disagreement.
- Scenario A prediction error.
- Scenario B prediction error.

Kruskal-Wallis and Spearman tests are adjusted
within separate test-specific families.

Undefined hypotheses remain in the family size
through conservative p-value placeholders during
adjustment, while their reported adjusted values
remain undefined.

The final hypothesis roster and correction families
require confirmation before the scientific analysis.

Multiple-testing correction does not itself resolve
source-group dependence.

## 10. Source-group bootstrap

The proposed uncertainty analysis uses:

- 2,000 bootstrap replicates.
- Random seed 42.
- 95% percentile confidence intervals.
- Source record groups as sampling units.
- Minimum valid replicate fraction of 95%.

For each replicate, source record groups are sampled
with replacement.

All observations belonging to a sampled group receive
the same group multiplicity.

Repeated predictions belonging to the same source
group remain together.

The same bootstrap draw is used across missingness
strata when calculating paired contrasts.

Supported statistics are:

- Low mean.
- Medium mean.
- High mean.
- Medium minus Low.
- High minus Low.
- High minus Medium.

High minus Low is the proposed primary contrast,
subject to methodological confirmation.

The descriptive bootstrap uses equal segment
weighting.

The training-only sensitivity bootstrap uses
equal held-out prediction weighting.

Missingness thresholds and model predictions are
held fixed during resampling.

Models are not retrained and thresholds are not
refitted within bootstrap replicates.

The intervals therefore quantify conditional
sampling uncertainty, not the full uncertainty
of the model training procedure.

Intervals are pointwise, not simultaneous.

Undefined bootstrap replicates are retained as
missing values. Intervals are not reported when
the valid replicate requirement is not satisfied.

## 11. Numerical implementation

Runtime warnings were observed during matrix
multiplication in the local numerical environment:

- Python 3.11.18.
- NumPy 2.2.6.
- Apple arm64 architecture.
- Accelerate BLAS/LAPACK configuration.

Warnings were reproduced using finite synthetic
inputs with mixed and float64 matrix multiplication.

The exact underlying cause was not established.

The affected floating-point bootstrap calculations
were replaced with explicit NumPy einsum operations.

Warnings were not suppressed and dependency
versions were not changed.

Numerical validation included:

- 30,000 numerical comparison checks.
- 36,000 bootstrap regression comparisons.
- Up to 1,357 synthetic source groups.
- 2,000 bootstrap replicates.
- Independent expanded-sample reference calculations.
- Strict runtime-warning validation.

All reported numerical validation checks passed.

## 12. Permanent unit tests

The H3 infrastructure includes 56 permanent tests.

| Test category | Tests |
|---|---:|
| Input validation | 4 |
| Stratification | 8 |
| Descriptive statistics | 8 |
| Multiple testing | 5 |
| Error aggregation | 13 |
| Bootstrap foundation | 10 |
| Bootstrap contrasts | 7 |
| Numerical regression | 1 |
| Total | 56 |

The tests cover invalid inputs, boundary ties,
constant outcomes, repeated predictions, weighting,
independent resampling, reproducibility, and
numerical stability.

All 56 tests passed with RuntimeWarning treated
as an error.

## 13. Integration smoke test

The infrastructure was validated against eight
existing prediction experiments.

| Scenario | Model | Reader |
|---|---|---|
| A | RF | Not applicable |
| A | CNN | Not applicable |
| A | XGBoost | Not applicable |
| A | Ridge | Not applicable |
| A | Ridge_Raters | Not applicable |
| B | XGBoost | doctor1 |
| B | XGBoost | doctor2 |
| B | XGBoost | doctor3 |

Integration validation totals:

- 8 completed experiments.
- 88,824 held-out prediction rows.
- 29,608 descriptive aggregation rows.
- 29,984 training-only aggregation rows.
- Prediction weighting validation: PASS.
- Source integrity validation: PASS.
- Runtime warnings: none.

This is an infrastructure smoke-test roster,
not the final scientific model roster.

No final H3 hypothesis tests or real-data bootstrap
confidence intervals were produced.

## 14. Repository regression validation

The complete repository regression suite passed.

- Existing tests: 151.
- New H3 tests: 56.
- Total tests: 207.
- Failed tests: 0.
- Repository regression runtime: 7.146 seconds.
- Strict H3 regression runtime: 0.982 seconds.

Source syntax, file whitespace, and source integrity
checks also passed.

## 15. Implementation artifacts

- [H3 analysis implementation](../src/h3_analysis.py)
- [H3 permanent tests](../tests/test_h3_analysis.py)

Validated source SHA256:

    fa6c232f31051d26c0c4ac3dfc30d66ace90388fa2b63d40b2292befb7e80881

Validated test SHA256:

    2c4f58ef85eaddc51979a3b2ebde9f3eab79d47453aad1f1c73c61e7de4aa2a2

## 16. Limitations and pending decisions

The analysis is observational and does not establish
a causal relationship between missingness and
expert disagreement.

Source record groups are not verified patient IDs.

The dataset contains ratings from only three experts.

External validation and clinical outcome validation
are unavailable.

Segment-level rank tests do not directly account
for source-group dependence.

Bootstrap inference is conditional on fixed
predictions and fixed thresholds.

The final model roster, primary contrast,
hypothesis families, and interpretation strategy
require methodological confirmation.

The CNN maximum-epoch approval and CPU/MPS training
equivalence limitations remain separate open issues.

The H3 infrastructure does not resolve these issues.

## 17. Turn 6 execution requirements

Before scientific H3 execution:

1. Confirm the final methodological decisions.
2. Validate the complete prediction roster.
3. Preserve separate Scenario A and B analyses.
4. Generate descriptive group summaries.
5. Execute the planned statistical tests.
6. Apply the confirmed multiple-testing correction.
7. Generate source-group bootstrap intervals.
8. Perform the training-only sensitivity analysis.
9. Produce reproducible tables and figures.
10. Report findings with appropriate limitations.

The current implementation is an analysis
infrastructure deliverable, not a completed
scientific hypothesis evaluation.
