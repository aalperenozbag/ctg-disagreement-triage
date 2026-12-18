# Channel Ablation Methodology

## 1. Objective

The channel ablation analysis investigates the incremental
predictive contribution of FHR, UA and AFM-derived information
to expert disagreement prediction.

The analysis evaluates predictive utility rather than causal
or clinical importance.

This document describes the infrastructure prepared during
Turn 4. Real channel ablation experiments are reserved for
Turn 6.

## 2. Dataset and evaluation unit

The official dataset contains 3,701 CTG segments from 1,357
source record groups.

Each segment contains 1,024 samples per signal channel.

The source record group is used as the grouping unit for
cross-validation and uncertainty estimation. It must not
be interpreted as a verified unique patient identifier.

The official workbook, feature definitions, target definitions
and group-aware folds remain unchanged.

## 3. Ablation conditions

Three cumulative channel conditions are supported:

| Condition | FHR | UA | AFM |
|---|---|---|---|
| fhr_only | Included | Excluded | Excluded |
| fhr_ua | Included | Included | Excluded |
| full | Included | Included | Included |

The primary comparisons are:

- FHR + UA versus FHR only.
- Full versus FHR + UA.
- Full versus FHR only.

These comparisons measure incremental predictive utility
under the specified model and evaluation protocol.

They do not establish causal channel importance.

## 4. Random Forest implementation

Random Forest ablation is implemented through feature selection.

Feature dependencies are defined centrally in
src/channel_ablation.py.

Cross-channel features are included only when all required
signal channels are available in the selected condition.

The official feature ordering is preserved.

| Condition | Scenario A | Scenario B |
|---|---:|---:|
| fhr_only | 54 | 55 |
| fhr_ua | 84 | 85 |
| full | 90 | 91 |

Scenario B contains one additional known-reader score.

Median imputation, variance filtering and model fitting
remain restricted to the corresponding training partitions.

The effective feature count after variance filtering may
be smaller than the initial selected feature count.

## 5. CNN implementation

CNN ablation uses post-normalization zero masking.

The input tensor retains its original three-channel shape.

| Condition | Channel mask |
|---|---|
| fhr_only | [1, 0, 0] |
| fhr_ua | [1, 1, 0] |
| full | [1, 1, 1] |

The CNN architecture and parameterization are preserved
across channel conditions within each scenario.

Excluded channels are set to zero after normalization
and before dataset construction and model execution.

The original signal arrays are not modified.

This design isolates channel information without introducing
architecture-size differences between ablation conditions.

## 6. Normalization and missing values

FHR and UA normalization parameters are estimated using
finite observations from the corresponding training partition.

Validation and held-out test signals are transformed using
the training-derived parameters.

Missing FHR and UA observations are represented by zero
after normalization.

AFM is represented as a binary observation availability mask.

Channel masking is applied after these transformations.

No validation or test observations may contribute to
normalization parameter estimation.

## 7. AFM interpretation

The available AFM values in the current dataset are constant.

The AFM channel therefore does not provide meaningful
movement amplitude or within-segment movement variability.

RF AFM features represent signal availability and quality.

CNN AFM inputs represent observation availability.

Any incremental benefit associated with AFM must be
interpreted as availability or quality-related predictive
information, not evidence of fetal movement dynamics.

## 8. Scenario A and Scenario B

Scenario A predicts expert disagreement without an observed
reader score, using the official D_SD target.

Scenario B includes one known reader score and predicts
the corresponding official reader-specific disagreement target.

The three Scenario B rotations are:

- doctor1: D_B_doctor1
- doctor2: D_B_doctor2
- doctor3: D_B_doctor3

The known reader score is preserved across all channel
conditions.

CNN reader-score normalization is fitted on training
partitions only.

Scenario A is the primary analysis and Scenario B is
supplementary, consistent with the reported team direction.

The final ablation experiment roster remains subject to
team and supervisor confirmation.

## 9. Group-aware nested cross-validation

All channel conditions use the official group-aware
cross-validation partitions.

The evaluation design consists of:

- Three repetitions.
- Five outer folds per repetition.
- Three inner folds per outer training partition.
- Official repetition seeds 42, 43 and 44.

Each completed real experiment is expected to produce
11,103 held-out predictions across 15 outer folds.

The same source record group must not appear in both
training and held-out partitions within a fold.

The official fold definitions are not regenerated
for real ablation experiments.

## 10. Hyperparameter selection

The proposed protocol uses the same search space and
selection criteria across channel conditions.

Hyperparameters are selected independently within the
inner training and validation partitions.

Outer test results must not influence model selection,
epoch selection or preprocessing decisions.

For CNN, the outer refit epoch count is derived from
the median selected inner-fold epoch count.

The final training configuration must be frozen before
real ablation execution.

The maximum-epoch configuration and execution-device
methodology require academic confirmation.

## 11. Evaluation metrics

The primary regression metrics are:

- Mean absolute error (MAE).
- Root mean squared error (RMSE).
- Spearman rank correlation.

Average precision (AP) is used for high-disagreement
ranking evaluation.

High-disagreement thresholds must be derived from the
corresponding outer training partition.

All comparisons must preserve the official held-out
segment identities and target values.

Lower MAE and RMSE indicate better regression performance.

Higher Spearman correlation and AP indicate better
ranking performance.

## 12. Proposed uncertainty estimation

Paired source-record-group bootstrap comparisons are
proposed for the real ablation analysis.

The proposed configuration uses 2,000 bootstrap
replications and 95 percent percentile confidence intervals.

The same bootstrap draws must be applied to paired
channel conditions.

Repeated predictions from the same segment must not
be treated as independent observations.

The final aggregation rules and comparison families
must be confirmed before real analysis.

Bootstrap intervals based on fixed held-out predictions
do not quantify the full uncertainty of model retraining.

## 13. Experiment isolation

Each model, scenario, reader and channel condition has
a distinct experiment identity and output directory.

Ablation outputs are separated from existing baseline
model results under results/channel_ablation.

Experiment manifests record configuration, input hashes,
source references and channel settings.

Completed fold checkpoints contain file checksums and
experiment identity metadata.

Foreign channel-condition checkpoints are rejected.

Legacy checkpoints are also isolated from ablation
checkpoints.

Legacy-to-legacy identity protection is not extended
by this ablation-specific mechanism.

Resume execution must preserve completed checkpoints
and recompute only missing folds.

## 14. Supported experiment combinations

The infrastructure supports:

- Two model families: RF and CNN.
- Four scenario/reader combinations.
- Three channel conditions.

This yields 24 supported ablation experiment identities.

Supported identities do not constitute an approved
requirement to execute all 24 real experiments.

The final experiment roster must be agreed before Turn 6.

## 15. Regression validation

Permanent regression tests are provided in:

- tests/test_channel_ablation_rf.py
- tests/test_channel_ablation_cnn.py

The validation covers:

- Channel selection and masking.
- Feature dependency preservation.
- Known-reader score preservation.
- Train-only normalization.
- AFM availability representation.
- Excluded-channel invariance.
- Input mutation protection.
- Nested cross-validation execution.
- Resume result equivalence.
- Legacy/full compatibility.
- Checkpoint identity isolation.

The RF tests use synthetic features aligned with the
official 3,701-segment fold structure.

The CNN tests use 24 synthetic segments from 12 groups,
CPU execution, one thread and one training epoch.

These are software regression experiments, not scientific
performance experiments.

## 16. Observed regression results

The permanent regression suite completed successfully:

| Validation | RF | CNN |
|---|---:|---:|
| Test methods | 11/11 | 11/11 |
| Nested CV combinations | 12/12 | 12/12 |
| Held-out synthetic predictions | 133236 | 864 |
| Nested CV checkpoints | 180 | 180 |
| Resume combinations | 4/4 | 4/4 |
| Resume table comparisons | 24/24 | 24/24 |
| Preserved resume checkpoints | 56/56 | 56/56 |
| Recomputed outer folds | 4/4 | 4/4 |
| Foreign checkpoint or identity rejection | 12/12 | 12/12 |

CNN legacy/full nested equivalence passed for all four
scenario/reader combinations.

Numerical equivalence tests use absolute and relative
tolerances of 1e-10.

Execution-time columns are excluded from numerical
equivalence comparisons.

The RF permanent isolation test validates checkpoint
identity helper functions. Actual copied-checkpoint
rejection was additionally verified in a separate
synthetic integration test.

The CNN permanent isolation test verifies rejection
of actual copied checkpoints.

## 17. Reuse of existing full-channel results

Existing full-channel results must not be automatically
treated as interchangeable with new ablation outputs.

Reuse requires an explicit compatibility audit covering
inputs, folds, preprocessing, hyperparameters, seeds,
device configuration and model implementation.

Synthetic legacy/full equivalence supports software
compatibility but does not independently establish
real-data or cross-device equivalence.

## 18. Limitations

The current dataset has three expert readers and lacks
external validation.

AFM is an availability representation rather than a
movement amplitude measurement.

The cumulative ablation design does not estimate every
possible channel interaction.

RF and CNN use different channel exclusion mechanisms.

CPU and MPS training-gradient equivalence has not been
established under the previously tested tolerance.

The final CNN execution configuration requires academic
confirmation.

Synthetic regression success does not demonstrate
clinical validity or real-data ablation performance.

The system predicts disagreement and is not a clinical
diagnostic system.

## 19. Execution status

Turn 4 infrastructure implementation: completed.

Permanent RF and CNN ablation regression tests: passed.

Final repository-wide regression validation: passed.

Real channel ablation training: completed.

New ablation experiments: 16/16 completed.

Legacy full-channel baselines: 8/8 reused after compatibility checks.

Scientific experiment results: 24/24 available.

Paired source-group bootstrap analysis: completed.

Visualization and result table generation: completed.

Scientific channel contribution findings: documented separately.

Final academic approval: pending.


## 20. Turn 6 execution record

### 20.1 Completed experiments

| Model | Scenario | New runs | Legacy baselines | Total |
|---|---|---:|---:|---:|
| RF | A | 2 | 1 | 3 |
| RF | B | 6 | 3 | 9 |
| CNN | A | 2 | 1 | 3 |
| CNN | B | 6 | 3 | 9 |
| Total | | 16 | 8 | 24 |

- 3,701 CTG segments.
- 1,357 source-record groups.
- 15 outer folds per experiment.
- 360 evaluated outer folds.
- 266,472 held-out prediction rows.

### 20.2 Data and baseline compatibility

All 24 experiments passed official held-out segment,
target and group alignment checks.

The official workbook, folds, targets, features and
configuration passed input integrity validation.

Eight legacy full-channel baselines were reused after
compatibility checks.

General CPU-MPS numerical equivalence has not been established.

### 20.3 CNN execution configuration

- Device: MPS.
- CPU threads: 4.
- Maximum epochs: 100.
- Batch size: 32.
- Crop length: 900.
- Dropout: 0.3.
- Optimizer: Adam.
- Learning rate: 0.001.
- Huber loss delta: 1.
- Early stopping patience: 15.
- Selection criterion: inner MAE.
- Outer refit: median selected inner-fold epoch count.

Academic confirmation remains pending.

### 20.4 Executed bootstrap methodology

| Parameter | Value |
|---|---|
| Resampling unit | Source-record group |
| Bootstrap replications | 2,000 |
| Seed | 42 |
| Confidence level | 95% |
| Interval method | Percentile |
| Aggregation | Equal-weight outer-fold mean |
| Paired resampling | Yes |
| Fixed predictions | Yes |
| Model retraining | No |
| Multiple comparison adjustment | No |
| Difference direction | Candidate minus baseline |

### 20.5 Bootstrap results

- 24 pairwise channel comparisons.
- 96 available metric-specific difference intervals.
- 66 nominal intervals excluding zero.
- 30 nominal intervals including zero.
- 192,000 bootstrap metric-difference rows.
- 2,000 valid draws per comparison and metric.

All 96 difference intervals were recomputed and verified
from the stored bootstrap draws.

### 20.6 Numerical validation

The initial matrix-based weighted-mean calculation
produced runtime warnings.

An explicit weighted-sum alternative passed 720 numerical
comparisons across all 24 experiments.

The maximum observed absolute difference was 2.55e-11.

The alternative was applied locally in the analysis script.
The shared bootstrap implementation was not modified.

The final pilot and full analysis completed with runtime
warnings configured as errors.

### 20.7 Generated artifacts

- src/analyze_channel_ablation.py
- src/visualize_channel_ablation.py
- reports/channel_ablation_analysis/bootstrap_manifest.json
- reports/channel_ablation_analysis/visualization_manifest.json
- Paired bootstrap confidence interval table.
- Compressed bootstrap draws.
- 15 figures at 300 DPI.
- Four result tables.

### 20.8 Scientific interpretation

UA-related predictive contributions were more consistent
for Random Forest than for CNN.

AFM-related contributions varied across models and tasks.

AFM findings concern observation availability and data
quality rather than fetal movement dynamics.

Detailed results are available in
[channel-ablation-findings.md](channel-ablation-findings.md).

### 20.9 Limitations and approval status

Confidence intervals are nominal and not adjusted for
multiple comparisons.

Fixed-prediction bootstrap intervals do not capture the
full uncertainty associated with model retraining.

Channel ablation does not establish causal or clinical
importance.

Computational analysis and artifact generation are complete.

Final academic approval, comparison-family decisions
and supervisor review remain pending.
