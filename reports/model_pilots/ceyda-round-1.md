# Round 1 Progress Report — Ceyda

Date: 2026-12-15

## 1. Dataset and Feature Validation

- 3,701 CTG segments.
- 1,357 source record groups.
- 90 signal-derived features.
- 1,024 samples per channel.
- 15 outer folds and 45 inner folds validated.
- No source-group overlap detected.
- Doctor-derived features excluded from model inputs.
- Dataset and configuration checksums verified.
- Raw signal values and missing masks verified against
  the original Excel dataset.

## 2. Standard Python Environment

- Python 3.11.18.
- Project requirements installed.
- Dependency compatibility checks passed.
- All 47 repository unit tests passed.

## 3. Random Forest

- Median imputation.
- Training-only constant feature removal.
- 12 predefined hyperparameter combinations.
- Group-aware nested cross-validation.
- Shared training API and evaluation metrics integrated.

### Python 3.11 CPU Pilot

- MAE: 0.695238
- RMSE: 0.957283
- Spearman: 0.947988
- Average precision: 0.913346
- Fit time: 3.8499 seconds

## 4. One-Dimensional CNN

- Input shape: 3 x 1024.
- Four convolutional blocks: 32, 64, 128, 128.
- Kernel size: 7.
- Global average pooling.
- Dropout: 0.3.
- Trainable parameters: 188,225.
- Huber loss and Adam optimizer.
- Learning rate: 0.001.
- Early stopping patience: 15.
- Training-only random cropping to 900 samples.
- Training-only amplitude augmentation on normalized
  FHR and UA channels.
- AFM represented as an observation availability mask.
- Training-only normalization.
- Missing normalized values replaced with zero.

### Python 3.11 CPU Pilot

- Epochs: 5
- MAE: 1.769778
- RMSE: 2.453206
- Spearman: 0.747500
- Average precision: 0.767841
- Fit time: 131.2505 seconds
- Maximum resident memory: approximately 732.45 MiB

## 5. Shared Training API Integration

Both RF and CNN were integrated with run_grouped_model.

The CNN selects the median of the three inner-fold
best epochs and refits a fresh model on outer training
records before outer-test inference.

Outer-test target values are not supplied to the
model adapters.

## 6. Integration Tests

Both adapters passed synthetic integration tests:

- 24 synthetic segments.
- 12 synthetic source groups.
- 15 outer folds.
- 45 inner folds.
- 72 predictions per model.
- Shared prediction schema verified.
- No duplicate predictions.

Additional CNN checks:

- 60 normalization records.
- 60 training history records.
- Training-only normalization means independently verified.
- All predictions finite.

RF output file generation was verified in a temporary
directory.

## 7. Limitations and Pending Decisions

- Official full model training has not started.
- Real outer-test data was not used in the pilots
  or synthetic adapter tests.
- Synthetic tests do not establish model performance.
- CNN synthetic testing used one epoch per fit.
- Long-run early stopping and official CNN output
  persistence require further verification.
- Maximum official CNN epoch count remains pending.
- Median epoch selection and AFM representation
  should be documented and reviewed by the team.
- Cross-environment pilot similarity does not establish
  full numerical equivalence.
- Official full training remains subject to the
  team merge and supervisor decision.

## 8. Final Validation

- Repository unit tests: 47/47 PASS.
- Python compilation: PASS.
- Git diff whitespace validation: PASS.
- RF synthetic integration: PASS.
- CNN synthetic integration: PASS.
