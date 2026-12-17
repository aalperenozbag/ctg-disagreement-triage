# Turn 4 - Integrated Methodology and Validation

## 1. Scope

This document summarizes the individual Turn 4
contributions covering Scenario B model adaptation,
model training, independent result validation and
the implementation of the analysis infrastructure
required for subsequent project stages.

Scenario A remains the primary scenario.
Scenario B provides supplementary evidence.

This document does not establish completion of
the entire team's Turn 4 milestone.

## 2. Dataset and provenance

The study uses the Fırat CTG dataset distributed
through Zenodo:

https://doi.org/10.5281/zenodo.22894097

Dataset license: CC BY 4.0.

The dataset contains:

- 3,701 segments.
- 1,357 source record groups.
- Three expert ratings per segment.
- FHR, UA and AFM signal channels.
- 1,024 samples per channel.

A sampling frequency of 1 Hz is assumed.

Source record groups are used as the grouping
unit for validation and resampling.

They are not confirmed patient identifiers.

The original workbook is preserved without
modification.

## 3. Signal preprocessing

Signal preprocessing preserves the distinction
between raw observations and processed values.

Raw missingness is measured before interpolation.

Short internal missing intervals of up to
14 samples are eligible for linear interpolation.

Longer intervals and unsupported boundary gaps
remain missing.

FHR quality assessment includes physiological
range checks and abrupt sample-to-sample changes.

UA quality assessment includes missingness,
variability and constant signal intervals.

AFM is treated separately because its available
recorded values are constant in the inspected
dataset.

AFM availability must not be interpreted as
movement intensity.

## 4. Feature representation

The reviewed feature set contains 90 signal
features:

| Feature category | Count |
|---|---:|
| FHR | 54 |
| UA | 26 |
| AFM | 6 |
| Cross-channel | 4 |
| Total | 90 |

Sequence identifiers are used for alignment,
not as predictive inputs.

Doctor-derived disagreement features are excluded
from the signal-only predictor set.

Scenario B adds exactly one available expert
rating to the reviewed signal representation.

The remaining expert ratings and disagreement
targets are not predictive inputs.

## 5. Target definitions

Scenario A predicts D_SD, the sample standard
deviation of the three expert ratings.

Scenario B predicts disagreement between the
two remaining experts conditional on one
available expert rating.

The three Scenario B rotations are:

- doctor1: D_B_doctor1
- doctor2: D_B_doctor2
- doctor3: D_B_doctor3

Official target definitions and target files
are preserved.

The scenarios represent different prediction
tasks and their error magnitudes must not be
interpreted as directly interchangeable.

## 6. Group-aware evaluation

The official repeated nested cross-validation
protocol is preserved:

- Three repeats.
- Five outer folds per repeat.
- Three inner folds.
- Seeds 42, 43 and 44.

Source groups are separated between training
and evaluation partitions.

Each complete experiment produces:

- 15 outer-fold evaluations.
- 45 inner-fold partitions.
- 11,103 held-out prediction records.

Each segment receives one held-out prediction
per repeat.

Repeated predictions are not treated as
independent observations.

## 7. Leakage prevention

The following operations are restricted to
the corresponding training partitions:

- Feature imputation.
- Variance-based feature filtering.
- Signal normalization.
- Available-reader score normalization.
- Hyperparameter selection.
- CNN early-stopping decisions.
- High-disagreement threshold estimation.

Outer-test targets are used for evaluation
rather than model fitting or model selection.

D_high is defined using the official
training-derived high-disagreement threshold.

Positive threshold ties are preserved according
to the official target definition.

## 8. Random Forest adaptation

Scenario A uses 90 reviewed signal features.

Scenario B uses 91 predictors:

- 90 reviewed signal features.
- One available expert rating.

The existing Random Forest hyperparameter
grid is preserved.

The pipeline uses training-fitted median
imputation, variance filtering and Random
Forest regression.

The three Scenario B rotations are trained
as separate experiments.

Different CPU thread counts were used across
the completed rotations.

Pilot comparisons supported numerical
agreement within the tested tolerance, but
bitwise equivalence is not claimed.

## 9. CNN adaptation

The CNN processes three input signal channels
through a one-dimensional convolutional
architecture.

Scenario B introduces the normalized available
expert rating after global signal pooling.

The other expert ratings are not supplied
to the network.

Signal and reader-score normalization
parameters are estimated from training data.

The completed Scenario B configuration uses:

- Maximum epochs: 100.
- Early-stopping patience: 15.
- Batch size: 32.
- Learning rate: 0.001.
- Dropout: 0.3.
- Training crop length: 900 samples.
- Adam optimizer.
- Huber loss with delta 1.
- MPS execution backend.

Outer refitting uses the median selected
inner-fold best epoch.

Academic approval of the final CNN training
configuration remains pending.

## 10. Computational reproducibility

The completed model experiments use Python
3.11 and the recorded dependency environment.

Model manifests preserve configuration,
input checksums and source provenance.

CPU and MPS forward evaluation comparisons
passed the tested numerical criteria.

However, the CPU/MPS gradient and parameter
update comparison did not satisfy all proposed
equivalence criteria.

Consequently, CPU/MPS training equivalence
has not been established.

MPS pilot repeatability is not evidence of
complete cross-device or bitwise training
reproducibility.

Existing model results are retained with
these limitations explicitly documented.

## 11. Scenario B independent validation

Six completed experiments were independently
validated:

- RF with doctor1, doctor2 and doctor3.
- CNN with doctor1, doctor2 and doctor3.

The validation covers:

- 90 outer-fold evaluations.
- 66,618 held-out predictions.
- Official fold and target alignment.
- Group separation.
- Checkpoint consistency.
- Manifest and artifact integrity.
- Independent metric recomputation.

Detailed evidence is maintained in:

reports/scenario_b_validation/

The validation does not constitute independent
retraining of the six experiments.

## 12. Scenario B descriptive results

Unweighted means across the three reader
rotations are:

| Model | MAE | RMSE | Spearman | AP |
|---|---:|---:|---:|---:|
| RF | 0.548143 | 0.884122 | 0.976920 | 0.955059 |
| CNN | 2.017276 | 2.719279 | 0.832816 | 0.800202 |

RF has more favorable descriptive mean values
than CNN for these four metrics.

These results do not establish statistical
superiority without the corresponding paired
uncertainty analysis.

They are not a complete team-wide model
comparison.

## 13. H3 analysis infrastructure

The H3 module supports investigation of
associations between FHR missingness,
expert disagreement and held-out prediction
errors.

Implemented components include:

- Descriptive missingness strata.
- Training-only missingness thresholds.
- Repeat-aware error aggregation.
- Kruskal-Wallis analysis.
- Spearman association analysis.
- Multiple-testing adjustment.
- Source-group bootstrap contrasts.

The detailed methodology is available in:

[h3-analysis-methodology.md](h3-analysis-methodology.md)

Scientific H3 execution remains reserved
for Turn 6.

## 14. Channel ablation infrastructure

The implemented channel conditions are:

| Condition | RF signal features |
|---|---:|
| FHR only | 54 |
| FHR and UA | 84 |
| FHR, UA and AFM | 90 |

Scenario B retains the available reader score
under every channel condition.

CNN ablation uses post-normalization channel
masking while preserving the architecture.

Separate experiment identities and checkpoint
validation prevent cross-condition result reuse.

The detailed methodology is available in:

[channel-ablation-methodology.md](channel-ablation-methodology.md)

Real channel ablation training has not
been executed.

## 15. Error analysis infrastructure

The implemented error analysis supports:

- Fold-local review-budget selection.
- Missed-high and false-alarm classification.
- Repeat-aware segment aggregation.
- Deterministic example prioritization.
- Source-group diversity restrictions.
- Raw signal visualization.
- Proposed Figure 5 generation.
- Output manifests and artifact checksums.

The proposed scientific protocol selects
up to 20 examples per error category.

The final model and review budget remain
pending.

The detailed methodology is available in:

[error-analysis-methodology.md](error-analysis-methodology.md)

Scientific error selection has not been
executed.

## 16. Infrastructure validation

The completed infrastructure has been
validated through permanent regression
tests and temporary integration tests.

| Component | New permanent tests |
|---|---:|
| H3 analysis | 56 |
| RF channel ablation | 11 |
| CNN channel ablation | 11 |
| Error analysis | 43 |
| Total | 121 |

The full repository regression contains
272 tests.

All 272 tests passed in 239.296 seconds,
with zero failures, errors or skipped tests.

Thirteen protected source, test and
documentation files retained their checksums
during the regression.

Error analysis check-only integration
validated 155,442 existing prediction records
across 14 experiments.

Synthetic full CLI integration validated
44,412 prediction records across four
scenario and reader combinations.

Temporary outputs were removed after
validation.

Synthetic integration results are not
scientific findings.

## 17. Scientific and clinical limitations

The following limitations remain applicable:

- Only three expert ratings are available.
- No independent external validation cohort
  has been evaluated.
- Source groups are not confirmed patient IDs.
- Sampling frequency is assumed to be 1 Hz.
- AFM contains availability information rather
  than meaningful movement intensity.
- Clinical outcomes such as fetal pH and
  Apgar scores are not available for validation.
- Repeated predictions are statistically
  dependent.
- Selected error examples are not representative
  random samples.
- Channel ablation does not establish causality.
- Clinical expert assessment remains pending.
- CNN academic configuration approval remains
  pending.
- CPU/MPS training equivalence is not established.

The models estimate expert disagreement for
review prioritization.

They are not validated clinical diagnostic
systems.

## 18. Remaining project dependencies

Turn 5 requires coordinated model predictions,
review-budget evaluation, uncertainty analysis
and combined reporting.

Turn 6 requires scientific execution of H3,
channel ablation and error analysis using
the agreed experimental protocol.

Turn 7 requires final scientific writing,
figures, supplementary material and
presentation preparation.

The final model roster, review budget,
ablation execution roster and publication
figure designs require team coordination.

## 19. Individual Turn 4 status

Completed:

- Scenario B RF and CNN adaptation.
- Pilot experiments.
- Three RF reader rotations.
- Three CNN reader rotations.
- Independent Scenario B result validation.
- H3 analysis infrastructure.
- Channel ablation infrastructure.
- Error analysis infrastructure.
- Permanent regression tests.
- Component methodology documentation.
- Integrated methodology documentation.

Pending:

- Controlled Git integration.
- Final integrated repository validation.
- Commit and push.
- Pull request and review.
- Team milestone confirmation.

No scientific Turn 6 analyses are claimed
as completed.
