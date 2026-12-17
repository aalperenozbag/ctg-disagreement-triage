# Scenario B: RF and CNN Pilot Experiments

## 1. Objective

The purpose of these pilot experiments was to verify
the functional adaptation of Random Forest (RF) and
the one-dimensional convolutional neural network
(CNN) to Scenario B before full nested
cross-validation experiments.

Scenario B assumes that one expert rating is
available at prediction time. The prediction target
is the mean absolute difference between the known
expert rating and the two remaining expert ratings.

Three reader rotations were evaluated independently.

## 2. Dataset and Evaluation Protocol

The dataset contains 3,701 CTG segments from
1,357 source record groups. Each segment contains
1,024 samples per signal channel.

All pilot experiments used the existing official
group-aware folds:

- Repeat: 1
- Outer fold: 1
- Inner fold: 1
- Seed: 42
- Inner training segments: 1,894
- Inner validation segments: 852
- Outer test evaluation: not performed

The high-disagreement threshold was calculated
from the inner training targets using the
80th percentile.

No outer test labels were used for model fitting,
normalization, or pilot evaluation.

## 3. Random Forest Adaptation

The RF input consisted of 90 signal-derived
features and one known reader score.

The pilot configuration was:

- Number of trees: 300
- Maximum depth: 8
- Minimum samples per leaf: 5
- CPU threads: 4

Missing-value imputation and constant-feature
filtering were fitted on the training partition.

All three rotations retained 87 of the 91 input
features, including the known reader score.

The following four constant features were removed:

- fhr_processed_outlier_ratio
- fhr_brady_runs_ge600s
- afm_std
- afm_is_constant

## 4. CNN Adaptation

The CNN used FHR, UA, and AFM input channels.
AFM was represented as an availability mask.

The known reader score was standardized using
training-only statistics and concatenated with
the 128-dimensional signal representation after
global pooling.

The regression head therefore received
129 input values.

The pilot configuration was:

- Maximum epochs: 5
- Batch size: 32
- Learning rate: 0.001
- Dropout: 0.3
- Training crop length: 900 samples
- Optimizer: Adam
- Loss: Huber
- Selection criterion: inner validation MAE
- CPU threads: 4

Both CPU and Apple MPS devices were evaluated.

The best validation checkpoint was restored
before final pilot metric calculation.

## 5. Pilot Results

| Model | Device | Reader | MAE | RMSE | Spearman | AP | Fit time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| RF | cpu | doctor1 | 0.568997 | 0.839870 | 0.967449 | 0.930586 | 4.2658 |
| RF | cpu | doctor2 | 0.829439 | 1.195077 | 0.961547 | 0.894460 | 3.9788 |
| RF | cpu | doctor3 | 0.723553 | 1.166556 | 0.978065 | 0.970075 | 4.1055 |
| CNN | cpu | doctor1 | 1.684082 | 2.376001 | 0.785158 | 0.799237 | 115.1085 |
| CNN | cpu | doctor2 | 2.701411 | 3.390684 | 0.761452 | 0.746193 | 113.3599 |
| CNN | cpu | doctor3 | 2.951698 | 3.996127 | 0.758230 | 0.811277 | 113.0515 |
| CNN | mps | doctor1 | 1.808666 | 2.545088 | 0.761818 | 0.793266 | 10.6314 |
| CNN | mps | doctor2 | 2.531629 | 3.626231 | 0.762428 | 0.737498 | 8.9192 |
| CNN | mps | doctor3 | 2.657885 | 3.618989 | 0.770648 | 0.842025 | 8.7128 |

## 6. Mean Results Across Reader Rotations

The following values are unweighted arithmetic
means across the three reader rotations.

| Model | Device | MAE | RMSE | Spearman | AP |
|---|---|---:|---:|---:|---:|
| CNN | cpu | 2.445730 | 3.254271 | 0.768280 | 0.785569 |
| CNN | mps | 2.332727 | 3.263436 | 0.764965 | 0.790930 |
| RF | cpu | 0.707330 | 1.067168 | 0.969020 | 0.931707 |

RF achieved lower pilot MAE and RMSE and higher
Spearman correlation and AP than the five-epoch
CNN in all three rotations.

These observations are preliminary and do not
establish final model superiority.

## 7. CPU and MPS Runtime Comparison

| Reader | CPU (s) | MPS (s) | Speedup |
|---|---:|---:|---:|
| doctor1 | 115.1085 | 10.6314 | 10.8272x |
| doctor2 | 113.3599 | 8.9192 | 12.7096x |
| doctor3 | 113.0515 | 8.7128 | 12.9753x |

- Total CPU fitting time: 341.5199 seconds
- Total MPS fitting time: 28.2634 seconds
- Aggregate fitting speedup: 12.0835x
- Fitting time reduction: 91.7242%

The observed runtime advantage is specific to
these pilot experiments and this hardware.

CPU and MPS used identical signal and reader
normalization statistics. However, their training
trajectories and validation metrics differed.

Numerical equivalence between CPU and MPS
has not been established.

## 8. Independent Normalization Validation

All 24 signal normalization checks and all
12 reader-score normalization checks passed.

The maximum absolute signal normalization
difference was 4.469e-06.

CPU and MPS normalization settings matched
exactly for every reader rotation.

The RF and CNN reader inputs and target values
were aligned across all three rotations.

## 9. Data Leakage Controls

Independent partition checks confirmed:

- Zero segment overlap.
- Zero source group overlap.
- Training-only signal normalization.
- Training-only reader score normalization.
- Retention of the known reader score in RF.
- No outer test evaluation in the pilot runs.

The independently calculated training thresholds
were:

| Reader | Threshold | High validation segments |
|---|---:|---:|
| doctor1 | 14.75 | 180 |
| doctor2 | 21.85 | 178 |
| doctor3 | 22.35 | 176 |

These thresholds were independently reconstructed.
The pilot logs did not explicitly record the
threshold values, preventing a direct numerical
comparison with logged thresholds.

## 10. Checkpoint and Resume Validation

Separate synthetic integration tests verified
the three Scenario B reader rotations and
backward compatibility with Scenario A.

A controlled interruption simulation for CNN
reused 14 completed outer checkpoints and
retrained only the missing outer fold.

All 180 synthetic predictions matched the
original completed experiment.

The maximum absolute prediction difference
was 0.0.

This test used CPU execution and simulated
interruption at an outer-fold boundary.
It does not establish recovery from an actual
power failure or MPS interruption.

## 11. Limitations and Pending Decisions

These experiments are functional pilots,
not final nested cross-validation results.

Only one inner validation partition was
evaluated. No confidence intervals or
statistical significance claims are provided.

The five-epoch CNN configuration is not
the final approved training budget.

The following decisions remain pending:

- Approval of the full CNN epoch budget.
- CPU/MPS numerical equivalence assessment.

Scenario A and Scenario B use different
prediction targets. Their raw MAE values
must not be interpreted as a direct measure
of comparative model superiority.

Source record groups are not verified
patient identifiers.

The models estimate expert disagreement
and are not clinical diagnostic systems.

## 12. Reproducibility Artifacts

- [Pilot metrics](pilot_metrics.csv)
- [CPU/MPS comparison](cpu_mps_comparison.csv)
- [Pilot manifest](pilot_manifest.json)

All nine original pilot logs are archived
in this directory.

The manifest records artifact checksums,
source hashes at archival, and the base
Git commit.

Base Git commit: `1c84dcda5e3f9c9c1bb6b47620836024fd813690`

The pilot source worktree contained
uncommitted modifications. Source hashes
therefore supplement the base commit
identifier.

## 13. Conclusion

The RF and CNN Scenario B adaptations
successfully completed all nine real-data
pilot experiments.

Independent validation confirmed correct
reader alignment, training-only normalization,
and group-aware partition separation.

The RF implementation is ready for full
nested cross-validation preparation.

Full CNN training remains subject to
the pending epoch-budget and device
equivalence decisions.
