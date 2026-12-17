# Scenario B RF and CNN Validation Findings

## 1. Scope and status

All six Scenario B RF and CNN experiments were completed and independently validated.

Training commit: `9c1439dd0fb87d6296ad5e87c7cea06f3181d0e1`.

This report covers the individual RF and CNN contribution, not the complete team-level Scenario B comparison.

Scenario A remains the primary analysis; Scenario B is supplementary.

## 2. Dataset and target definition

The dataset contains 3,701 CTG segments from 1,357 source-record groups.

Scenario B uses one known expert score together with signal information to predict disagreement between the remaining two experts.

The known reader is rotated across doctor1, doctor2 and doctor3.

The source-record groups are not independently verified patient identifiers.

## 3. Cross-validation protocol

Repeated grouped nested cross-validation uses three repeats, five outer folds and three inner folds, with seeds 42, 43 and 44.

All six experiments use the official folds.

Each experiment contains 15 outer folds, 45 inner folds and 11,103 held-out predictions.

The six experiments contain 66,618 prediction rows and 90 outer folds in total. These rows are repeated predictions, not independent patients or independent observations.

## 4. Random Forest configuration

RF uses 90 signal-derived features and one known reader score.

Median imputation and variance filtering are fitted within the training partitions.

Hyperparameter selection uses inner MAE over the predefined 12-candidate grid.

All RF experiments use CPU execution. Doctor1 uses four threads; doctor2 and doctor3 use ten threads.

Earlier thread-comparison diagnostics supported numerical agreement within the specified tolerance, not bitwise equivalence.

## 5. CNN configuration

CNN uses the raw FHR and UA signals and the AFM availability mask.

The known reader score is standardized using training-only statistics and fused after global pooling.

All CNN rotations use MPS, four threads, a maximum of 100 epochs, patience 15, batch size 32, learning rate 0.001, dropout 0.3, crop length 900, Adam and Huber loss with delta 1.0.

The outer refit epoch count is the median of the three inner best epochs.

## 6. Final model results

Values are mean +/- sample standard deviation across the 15 outer folds.

| Model | Reader | MAE | RMSE | Spearman | AP |
|---|---|---:|---:|---:|---:|
| RF | doctor1 | 0.445184 +/- 0.020552 | 0.710330 +/- 0.049076 | 0.974328 +/- 0.004266 | 0.951351 +/- 0.010132 |
| RF | doctor2 | 0.627011 +/- 0.028101 | 0.960012 +/- 0.062298 | 0.973344 +/- 0.004026 | 0.938056 +/- 0.016358 |
| RF | doctor3 | 0.572235 +/- 0.033935 | 0.982026 +/- 0.077866 | 0.983089 +/- 0.003450 | 0.975770 +/- 0.008530 |
| CNN | doctor1 | 1.661364 +/- 0.291339 | 2.217439 +/- 0.319389 | 0.836573 +/- 0.024157 | 0.803045 +/- 0.033734 |
| CNN | doctor2 | 2.074238 +/- 0.195638 | 2.644516 +/- 0.251338 | 0.804593 +/- 0.029512 | 0.702198 +/- 0.054963 |
| CNN | doctor3 | 2.316225 +/- 0.373645 | 3.295880 +/- 0.383798 | 0.857283 +/- 0.012468 | 0.895362 +/- 0.023663 |

## 7. Reader-averaged results

The following values are unweighted means of the three reader-specific fold means.

| Model | MAE | RMSE | Spearman | AP |
|---|---:|---:|---:|---:|
| CNN | 2.017276 | 2.719279 | 0.832816 | 0.800202 |
| RF | 0.548143 | 0.884122 | 0.976920 | 0.955059 |

RF achieved better descriptive performance than CNN on all four metrics in all three reader rotations.

This does not establish statistical significance. Paired uncertainty analysis remains separate.

## 8. Independent RF validation

The earlier RF validation passed for all three reader rotations.

| Check | Validated count |
|---|---:|
| Outer folds | 45 |
| Held-out predictions | 33,309 |
| SHA-256 checks | 432 |
| Independently recomputed metrics | 180 |
| Outer source-group overlap | 0 |

## 9. Independent CNN validation

| Check | Validated count |
|---|---:|
| Input and source SHA-256 checks | 210 |
| Checkpoint SHA-256 checks | 270 |
| Checkpoint table comparisons | 270 |
| Outer folds | 45 |
| Inner folds | 135 |
| Held-out predictions | 33,309 |
| D_high labels | 33,309 |
| Independently recomputed metrics | 180 |
| Summary statistics | 36 |
| Source-group overlap | 0 |

## 10. Train-only normalization validation

All 180 normalization records were checked against independently recomputed statistics from the corresponding training partitions.

The validation covered 720 signal parameters and 360 known-reader parameters, for a total of 1,080 numerical comparisons.

There were 60 unique signal training partitions shared across the three reader rotations.

## 11. Training history and early stopping

All 135 inner histories and 45 outer refit histories were independently checked.

The 9,122 epoch records contain 7,326 inner epochs and 1,796 outer refit epochs.

All 135 inner trainings stopped before the 100-epoch limit under the patience rule.

| Reader | Best epoch mean | Best epoch range | Maximum trained epoch | Mean refit epochs |
|---|---:|---:|---:|---:|
| doctor1 | 30.69 | 8-54 | 69 | 32.40 |
| doctor2 | 46.67 | 21-84 | 99 | 47.27 |
| doctor3 | 40.44 | 19-67 | 82 | 40.07 |

These findings support the adequacy of the epoch ceiling for the observed runs, but do not prove hyperparameter optimality.

## 12. Floating-point threshold diagnostic

An initial independent validation using round-trip CSV parsing produced 12 D_high label mismatches across the three rotations.

The differences occurred at floating-point threshold boundaries.

Using the original default CSV parsing behavior restored exact agreement for all 33,309 CNN D_high labels.

No training results were modified and no numerical tolerance was relaxed.

Continuous-value validation used absolute and relative tolerances of 1e-10.

Future analyses must preserve the official threshold and CSV parsing conventions.

## 13. Device and reproducibility limitations

Earlier CPU/MPS forward-pass comparisons passed within their specified tolerances.

However, CPU/MPS gradient and optimizer-update equivalence was not established. The diagnostic failed 71 of 552 comparisons.

MPS was retained for the CNN experiments for consistency with Scenario A and practical execution time.

Academic approval of the CNN device and 100-epoch configuration remains pending.

Independent validation of fixed predictions does not establish full retraining reproducibility.

## 14. Interpretation and limitations

Scenario A and Scenario B predict different targets. Their absolute errors should not be interpreted as directly comparable evidence of scenario superiority.

The study is limited to three experts, one source dataset and no external validation.

AFM is represented as availability information rather than validated movement amplitude.

The models estimate expert disagreement, not clinical diagnosis or fetal outcome.

## 15. Artifact provenance

The accompanying checksum inventory records the existing experiment artifacts without modifying them.

Artifact paths refer to the local experiment directories. This inventory does not imply that every artifact has been published.

## 16. Outstanding work

Team-level model aggregation, paired uncertainty analysis, budget curves, H3 analysis, real channel ablation experiments and error analysis remain separate subsequent tasks.

## 17. Validation conclusion

All six individual Scenario B RF and CNN experiments completed the recorded independent result-validation procedure successfully.

Model retraining: NO.

Existing result modifications: NO.

Academic CNN configuration approval: PENDING.

CPU/MPS training equivalence: NOT ESTABLISHED.

Individual Scenario B result validation: PASS.

## 18. Recorded configurations

The following settings are taken directly from the six run manifests.

### RF - doctor1

```json
{
  "model": "RF",
  "reader": "doctor1",
  "settings": {
    "device": "cpu",
    "feature_count": 91,
    "grid": [
      {
        "max_depth": 4,
        "min_samples_leaf": 5,
        "n_estimators": 300
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 20,
        "n_estimators": 300
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 1,
        "n_estimators": 300
      },
      {
        "max_depth": null,
        "min_samples_leaf": 5,
        "n_estimators": 300
      },
      {
        "max_depth": 4,
        "min_samples_leaf": 20,
        "n_estimators": 500
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 1,
        "n_estimators": 500
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 5,
        "n_estimators": 500
      },
      {
        "max_depth": null,
        "min_samples_leaf": 1,
        "n_estimators": 500
      },
      {
        "max_depth": 4,
        "min_samples_leaf": 1,
        "n_estimators": 800
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 5,
        "n_estimators": 800
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 20,
        "n_estimators": 800
      },
      {
        "max_depth": null,
        "min_samples_leaf": 20,
        "n_estimators": 800
      }
    ],
    "grid_size": 12,
    "imputation": "median",
    "modeling_input_sha256": "a5819a3760c45ed0b5459a5722ad3d8680fc6ff8b0a9adb19ca9a97702b21cc3",
    "sample_count": 3701,
    "selection_metric": "inner_mae",
    "threads": 4,
    "variance_threshold": 0.0
  },
  "environment": {
    "machine": "arm64",
    "packages": {
      "numpy": "2.2.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "scipy": "1.15.3",
      "torch": "2.9.1",
      "xgboost": "3.0.2"
    },
    "python": "3.11.18",
    "system": "Darwin"
  }
}
```

### RF - doctor2

```json
{
  "model": "RF",
  "reader": "doctor2",
  "settings": {
    "device": "cpu",
    "feature_count": 91,
    "grid": [
      {
        "max_depth": 4,
        "min_samples_leaf": 5,
        "n_estimators": 300
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 20,
        "n_estimators": 300
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 1,
        "n_estimators": 300
      },
      {
        "max_depth": null,
        "min_samples_leaf": 5,
        "n_estimators": 300
      },
      {
        "max_depth": 4,
        "min_samples_leaf": 20,
        "n_estimators": 500
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 1,
        "n_estimators": 500
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 5,
        "n_estimators": 500
      },
      {
        "max_depth": null,
        "min_samples_leaf": 1,
        "n_estimators": 500
      },
      {
        "max_depth": 4,
        "min_samples_leaf": 1,
        "n_estimators": 800
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 5,
        "n_estimators": 800
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 20,
        "n_estimators": 800
      },
      {
        "max_depth": null,
        "min_samples_leaf": 20,
        "n_estimators": 800
      }
    ],
    "grid_size": 12,
    "imputation": "median",
    "modeling_input_sha256": "2f1d8950afd06303b6e31aee6adc92acafc70edb6eeca0fa9435b3420b292971",
    "sample_count": 3701,
    "selection_metric": "inner_mae",
    "threads": 10,
    "variance_threshold": 0.0
  },
  "environment": {
    "machine": "arm64",
    "packages": {
      "numpy": "2.2.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "scipy": "1.15.3",
      "torch": "2.9.1",
      "xgboost": "3.0.2"
    },
    "python": "3.11.18",
    "system": "Darwin"
  }
}
```

### RF - doctor3

```json
{
  "model": "RF",
  "reader": "doctor3",
  "settings": {
    "device": "cpu",
    "feature_count": 91,
    "grid": [
      {
        "max_depth": 4,
        "min_samples_leaf": 5,
        "n_estimators": 300
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 20,
        "n_estimators": 300
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 1,
        "n_estimators": 300
      },
      {
        "max_depth": null,
        "min_samples_leaf": 5,
        "n_estimators": 300
      },
      {
        "max_depth": 4,
        "min_samples_leaf": 20,
        "n_estimators": 500
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 1,
        "n_estimators": 500
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 5,
        "n_estimators": 500
      },
      {
        "max_depth": null,
        "min_samples_leaf": 1,
        "n_estimators": 500
      },
      {
        "max_depth": 4,
        "min_samples_leaf": 1,
        "n_estimators": 800
      },
      {
        "max_depth": 8,
        "min_samples_leaf": 5,
        "n_estimators": 800
      },
      {
        "max_depth": 16,
        "min_samples_leaf": 20,
        "n_estimators": 800
      },
      {
        "max_depth": null,
        "min_samples_leaf": 20,
        "n_estimators": 800
      }
    ],
    "grid_size": 12,
    "imputation": "median",
    "modeling_input_sha256": "d3d29ced48e176a06f69d3069127c50c3b36951ca97fc0f1e4df4894173b7efd",
    "sample_count": 3701,
    "selection_metric": "inner_mae",
    "threads": 10,
    "variance_threshold": 0.0
  },
  "environment": {
    "machine": "arm64",
    "packages": {
      "numpy": "2.2.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "scipy": "1.15.3",
      "torch": "2.9.1",
      "xgboost": "3.0.2"
    },
    "python": "3.11.18",
    "system": "Darwin"
  }
}
```

### CNN - doctor1

```json
{
  "model": "CNN",
  "reader": "doctor1",
  "settings": {
    "afm_representation": "availability_mask",
    "batch_size": 32,
    "crop_length": 900,
    "device": "mps",
    "dropout": 0.3,
    "epoch_selection": "median_inner_best",
    "huber_delta": 1.0,
    "known_reader_input": true,
    "learning_rate": 0.001,
    "loss": "Huber",
    "max_epochs": 100,
    "optimizer": "Adam",
    "patience": 15,
    "reader_score_fusion": "after_global_pooling",
    "reader_score_normalization": "train_only_zscore",
    "selection_metric": "inner_mae",
    "synthetic_test": false,
    "threads": 4
  },
  "environment": {
    "machine": "arm64",
    "packages": {
      "numpy": "2.2.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "scipy": "1.15.3",
      "torch": "2.9.1",
      "xgboost": "3.0.2"
    },
    "python": "3.11.18",
    "system": "Darwin"
  }
}
```

### CNN - doctor2

```json
{
  "model": "CNN",
  "reader": "doctor2",
  "settings": {
    "afm_representation": "availability_mask",
    "batch_size": 32,
    "crop_length": 900,
    "device": "mps",
    "dropout": 0.3,
    "epoch_selection": "median_inner_best",
    "huber_delta": 1.0,
    "known_reader_input": true,
    "learning_rate": 0.001,
    "loss": "Huber",
    "max_epochs": 100,
    "optimizer": "Adam",
    "patience": 15,
    "reader_score_fusion": "after_global_pooling",
    "reader_score_normalization": "train_only_zscore",
    "selection_metric": "inner_mae",
    "synthetic_test": false,
    "threads": 4
  },
  "environment": {
    "machine": "arm64",
    "packages": {
      "numpy": "2.2.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "scipy": "1.15.3",
      "torch": "2.9.1",
      "xgboost": "3.0.2"
    },
    "python": "3.11.18",
    "system": "Darwin"
  }
}
```

### CNN - doctor3

```json
{
  "model": "CNN",
  "reader": "doctor3",
  "settings": {
    "afm_representation": "availability_mask",
    "batch_size": 32,
    "crop_length": 900,
    "device": "mps",
    "dropout": 0.3,
    "epoch_selection": "median_inner_best",
    "huber_delta": 1.0,
    "known_reader_input": true,
    "learning_rate": 0.001,
    "loss": "Huber",
    "max_epochs": 100,
    "optimizer": "Adam",
    "patience": 15,
    "reader_score_fusion": "after_global_pooling",
    "reader_score_normalization": "train_only_zscore",
    "selection_metric": "inner_mae",
    "synthetic_test": false,
    "threads": 4
  },
  "environment": {
    "machine": "arm64",
    "packages": {
      "numpy": "2.2.6",
      "pandas": "2.2.3",
      "scikit-learn": "1.6.1",
      "scipy": "1.15.3",
      "torch": "2.9.1",
      "xgboost": "3.0.2"
    },
    "python": "3.11.18",
    "system": "Darwin"
  }
}
```
