# Ceyda - Round 2 Progress Report

Date: 2026-12-15
Scenario: A
Target: D_SD

## 1. Random Forest Development

- Shared grouped training API integrated.
- Group-aware nested cross-validation implemented.
- Training-only median imputation and feature filtering.
- Twelve hyperparameter combinations defined.
- Inner validation MAE used for model selection.
- Computational timing pilot completed.
- Synthetic nested CV integration validated.
- Official full training not started.

## 2. CNN Development

Architecture:

- Input: 3 x 1024.
- Four convolutional blocks: 32, 64, 128, 128.
- Kernel size: 7.
- Batch normalization, ReLU and max pooling.
- Global average pooling.
- Dropout: 0.3.
- Trainable parameters: 188225.

Training configuration:

- Huber loss, delta 1.
- Adam optimizer, learning rate 0.001.
- Batch size: 32.
- Early stopping patience: 15.
- Training-only random crop: 900 samples.
- Normalized FHR and UA amplitude augmentation: +/-5%.
- AFM represented as an availability mask.
- Fold-specific normalization.
- Median inner best epoch used for outer refitting.
- Outer test labels excluded from model selection.

The proposed maximum epoch count is 100.
Final epoch and device decisions remain pending.

## 3. Python 3.11 Pilot Results

Environment: Python 3.11.18.

Random Forest:

- MAE: 0.695238.
- RMSE: 0.957283.
- Spearman: 0.947988.
- AP: 0.913346.
- Fit time: 3.8499 seconds.

CNN CPU pilot:

- Epochs: 5.
- MAE: 1.769778.
- RMSE: 2.453206.
- Spearman: 0.747500.
- AP: 0.767841.
- Fit time: 131.2505 seconds.
- Maximum resident memory: approximately 732.45 MiB.

These are inner-validation pilot results.
They are not official outer-test performance estimates.

## 4. CNN Implementation Validation

Early stopping test:

- Best epoch: 3.
- Stopping epoch: 18.
- Best validation MAE: 1.0.
- Best model weights restored successfully.

Output persistence test:

- predictions.csv.gz
- fold_metrics.csv
- model_settings.csv
- training_history.csv
- normalization_settings.csv
- inner_validation.csv
- model_summary.csv

All seven files were written and read back successfully.

CLI validation:

- Pilot default: 5 epochs.
- Full training requires explicit epoch count.
- Invalid epoch counts rejected.
- CPU and MPS options supported.

Automated tests:

- Total tests: 53.
- Passed: 53.
- Failures: 0.
- Execution time: 4.113 seconds.

These validation tests used synthetic or mocked inputs.
No official full real-data training was performed.

## 5. Stage 6 Feasibility Results

Dataset:

- 3701 segments.
- 1357 source record groups.
- 90 signal-derived features.
- 15 quality-only features.
- 15 outer folds per model.

| Model | MAE | RMSE | Spearman | AP |
|---|---:|---:|---:|---:|
| K0 | 2.3353 | 3.0354 | Undefined | 0.1993 |
| K1 | 1.4596 | 1.9032 | 0.7405 | 0.7087 |
| K2 | 2.0843 | 2.9045 | 0.3561 | 0.1997 |
| K3 | 2.1246 | 2.9244 | 0.3665 | 0.1889 |
| M1 | 0.4750 | 0.6387 | 0.9736 | 0.9487 |

M1 achieved lower MAE than every baseline
in all 15 outer folds.

M1 versus K1:

- Relative MAE reduction: 67.46%.
- Absolute AP improvement: 0.2400.

M1 versus K2:

- Relative MAE reduction: 77.21%.
- Absolute AP improvement: 0.7490.

## 6. Signal Quality Interpretation

Absolute prediction errors were averaged across
three repetitions for each segment.

Nine channel-specific missingness groups were examined.

FHR:

- Mean disagreement increased with missingness.
- Low missingness mean D_SD: 10.0685.
- Medium missingness mean D_SD: 12.5169.
- High missingness mean D_SD: 14.3811.

UA:

- A weaker positive descriptive relationship
  between missingness and disagreement was observed.

AFM:

- An inverse descriptive relationship was observed.
- Valid AFM samples contain a constant value of 60.
- AFM availability should not be interpreted
  as physiological movement variability.

M1 achieved lower group-level MAE than K1
in all nine missingness groups.

Overall segment-weighted MAE:

- K1: 1.458704.
- M1: 0.474627.

Subgroup thresholds were calculated from the complete
dataset for descriptive purposes only.

These findings do not establish causality and
do not replace the formal H3 evaluation.

## 7. Paired Bootstrap Results - Team Integration

Bootstrap analysis performed by Mine.

Source:

results/2026-12-15/mine-feasibility/

Method:

- Paired source-group bootstrap.
- 1357 source groups.
- 15 outer folds.
- 11103 paired prediction rows.
- 2000 bootstrap draws.
- 2000 valid draws.
- Confidence level: 95%.
- Seed: 42.
- Fixed predictions without model refitting.

| Metric | M1 minus K2 | 95% CI |
|---|---:|---|
| MAE | -1.609330 | [-1.698444, -1.541427] |
| AP | +0.749014 | [0.727907, 0.762015] |

Both confidence intervals exclude zero.

The preliminary statistical continuation criterion
is satisfied for the available predictions.

The AP improvement exceeds the required 0.05 threshold.

Input and source prediction hashes were verified.
Fold and target differences relative to the original
manifest were attributable only to line endings.

Reported duplicate checks:

- Cross-group identical raw signal triplets: 0.
- Cross-group identical feature vectors: 0.

These checks do not exclude every possible
form of data leakage.

Mine's results were integrated through PR #11.

Main merge commit: 0c460b5.

## 8. Deliverables

Source code:

- src/cnn.py
- tests/test_cnn.py
- src/analyze_quality_model_performance.py
- src/visualize_quality_model_performance.py

Quality analysis:

- segment_level_errors.csv
- quality_group_summary.csv
- missingness_thresholds.csv
- quality_model_findings.md
- fhr_disagreement.png
- fhr_model_mae.png
- ua_disagreement.png
- ua_model_mae.png
- afm_disagreement.png
- afm_model_mae.png

Previous implementation and pilot details are
documented in ceyda-round-1.md.

## 9. Limitations and Pending Decisions

- Stage 6 results are preliminary pilot results.
- Full-grid status remains false.
- Common environment validation remains pending.
- Mine used Python 3.13.5 rather than Python 3.11.
- Feature provenance requires further review.
- High predictive performance warrants leakage checks.
- No subgroup confidence intervals were calculated.
- No external clinical validation was performed.
- No causal or clinical utility claims are made.
- CNN maximum epochs and device require agreement.
- Supervisor approval remains pending.

## 10. Round 2 Status

Individual RF and CNN implementation,
pilot validation, quality interpretation and
team bootstrap result review are complete.

Official full RF and CNN training has not started.

M2 closure remains subject to team review
and supervisor approval.
