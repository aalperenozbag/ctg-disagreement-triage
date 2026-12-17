# CPU–MPS CNN Training Compatibility Experiment

## 1. Objective

This supplementary Turn 4 experiment evaluates whether
training the same CNN on CPU and Apple MPS produces
comparable predictive performance under the existing
Scenario A experimental protocol.

The experiment does not replace the official Scenario A
or Scenario B model results.

## 2. Experimental Configuration

| Setting | Value |
|---|---|
| Scenario | A |
| Target | D_SD |
| Repeat | 1 |
| Outer fold | 1 |
| Random seed | 42 |
| Outer training segments | 2746 |
| Outer test segments | 955 |
| Inner folds | 3 |
| Maximum epochs | 100 |
| Early stopping patience | 15 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss | Huber, delta = 1.0 |
| Dropout | 0.3 |
| Training crop length | 900 |
| CPU threads | 4 |
| Hardware | Apple M4 |
| PyTorch | 2.9.1 |

Both experiments used identical initial model weights,
dataset partitions, model architecture, training
hyperparameters and train-only normalization.

The outer test set was not used for model selection,
early stopping or training.

## 3. Predictive Performance

| Metric | CPU | MPS | MPS relative change |
|---|---:|---:|---:|
| MAE | 1.462704 | 1.465041 | +0.16% |
| RMSE | 1.919558 | 2.032672 | +5.89% |
| Spearman | 0.818175 | 0.831994 | +1.69% |
| Average Precision | 0.775940 | 0.780413 | +0.58% |

Lower MAE and RMSE indicate better regression accuracy.
Higher Spearman and Average Precision indicate better
ranking performance.

All eight metric values were independently recalculated
from the saved outer-test predictions and validated.

## 4. Early Stopping and Refit

| Fold | CPU best epoch | CPU stopped epoch | MPS best epoch | MPS stopped epoch |
|---|---:|---:|---:|---:|
| Inner 1 | 40 | 55 | 44 | 59 |
| Inner 2 | 18 | 33 | 31 | 46 |
| Inner 3 | 60 | 75 | 53 | 68 |
| Outer refit | 40 | 40 | 44 | 44 |

Early stopping was triggered in all six inner-fold
training runs.

The outer refit epoch count was selected as the median
of the three inner-fold best epochs independently
for each device.

CPU completed 203 training epochs in total, while MPS
completed 217.

## 5. Computational Performance

| Measurement | CPU | MPS |
|---|---:|---:|
| Inner fold 1 fit (s) | 693.99 | 86.25 |
| Inner fold 2 fit (s) | 441.65 | 62.94 |
| Inner fold 3 fit (s) | 1041.50 | 102.42 |
| Total inner fit (s) | 2177.14 | 251.61 |
| Outer refit (s) | 579.50 | 81.59 |
| Total training (s) | 2756.64 | 333.20 |
| Test inference (s) | 5.438790 | 0.292218 |
| Total measured runtime (s) | 2762.30 | 333.86 |
| Mean training seconds per epoch | 13.58 | 1.54 |

MPS achieved an observed training speedup of 8.27x
and reduced measured training time by 87.91%.

The timing comparison includes the inner validation
procedures and training-input auditing overhead.
The devices were evaluated sequentially rather than
concurrently.

## 6. Validation and Reproducibility

The following checks passed:

- Input and source-code checksum consistency.
- Exact initial model-state checksum equality.
- Identical outer and inner dataset partitions.
- Source-record-group separation.
- Identical train-only normalization settings.
- Identical outer-test sequence identifiers.
- Identical outer-test targets and D_high labels.
- Independent recalculation of all eight test metrics.
- Early stopping and outer refit epoch validation.

The mean absolute difference between paired CPU and MPS
predictions was 1.063310, and the maximum absolute
difference was 2.938474.

## 7. Limitations

Identical seeds and initial weights do not guarantee
identical stochastic training trajectories across
different hardware backends.

The DataLoader random generator was not isolated from
the global PyTorch random generator. Consequently,
identical minibatch ordering and augmentation streams
were not established.

Device-specific dropout randomness may also contribute
to differences in the optimization trajectories.

Cumulative augmentation hashes cannot be directly
compared because the training runs stopped at different
epoch counts.

This experiment evaluates practical training performance
rather than strictly isolating hardware-level numerical
differences.

The experiment covers only one outer fold and one seed.
No predefined equivalence margin or statistical
equivalence test was applied.

The observed timing advantage is specific to this
hardware, software environment and training workload.

Previous gradient-level numerical discrepancies are
not resolved by this experiment.

## 8. Conclusion

CPU and MPS produced similar aggregate MAE values on
the selected Scenario A outer fold.

MPS achieved higher Spearman correlation and Average
Precision, while CPU achieved lower MAE and RMSE.

The RMSE increase of 5.89% and the differences between
individual predictions should not be overlooked.

MPS reduced measured training time by 87.91%, achieving
an observed speedup of 8.27x.

These findings provide practical support for the use
of MPS in the existing CNN experiments, subject to
supervisor review.

However, they do not establish statistical equivalence,
bitwise reproducibility or universal CPU–MPS compatibility.

No official Scenario A or Scenario B model results
were modified.
