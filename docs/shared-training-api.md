# Shared training API and prediction schema

`src.train.run_grouped_model` runs a model adapter on the shared `results/folds.csv`. It validates the outer and inner partitions, calculates the high-disagreement cutoff on each outer training partition, and returns two tables with outer-test predictions and fold metrics. It uses the shared MAE, RMSE, Spearman and average precision functions in `src/evaluation_metrics.py`.

## Connect an existing model

Pass the shared fold and target tables and an adapter with the signature `fit_fold(fold: FoldContext) -> pd.DataFrame`. The adapter receives the following fields.

| Field | Meaning |
| --- | --- |
| `repeat`, `outer_fold`, `seed` | Identifiers and seed for the current outer fold |
| `train_y` | Training target values indexed by `sequence_id` |
| `inner_folds` | Inner validation assignments indexed by the same training IDs |
| `test_ids` | Outer test IDs for generating predictions |
| `high_cutoff` | Outer training target's 80th percentile by default |

An adapter returns a DataFrame indexed by `sequence_id` with one `y_pred` for every test ID and an optional `y_score`. The runner checks coverage, aligns predictions to the shared order, and adds the held-out targets and labels for scoring.

- **Random Forest** looks up reviewed signal columns using `fold.train_y.index` and `fold.test_ids`. Keep the RF pipeline in the adapter. During inner validation, fit a fresh pipeline on the inner training records. Refit the selected pipeline on all outer training records for test prediction.
- **CNN** maps the same IDs to raw signal tensors and keeps its normalization, missing-value handling, and training loop in the adapter. Learn normalization and apply augmentation within the training partition used for that fit. Use `inner_folds` for early stopping or settings selection. Use the outer test tensors for prediction after training.

```python
import pandas as pd

from src.train import run_grouped_model

folds = pd.read_csv("results/folds.csv", dtype={"inner_fold": "Int64"})
targets = pd.read_csv("results/targets.csv")

def fit_rf_fold(fold):
    pipeline = make_rf_pipeline(random_state=fold.seed)
    pipeline.fit(signal_features.loc[fold.train_y.index], fold.train_y)
    prediction = pipeline.predict(signal_features.loc[fold.test_ids])
    return pd.DataFrame({"y_pred": prediction}, index=fold.test_ids)

predictions, metrics = run_grouped_model(
    folds, targets, fit_rf_fold, model="RF", only_folds={(1, 1)}
)
```

In the example, `make_rf_pipeline` is the model's pipeline factory and `signal_features` is a numeric feature table indexed by `sequence_id`. Pass a CNN adapter with the same signature and `model="CNN"`. Omit `only_folds` for the full 15-fold run. Log model-specific hyperparameters and selected epochs in a separate settings table keyed by `scenario`, `reader`, `model`, `repeat`, and `outer_fold`.

## Prediction output

| Columns | Meaning |
| --- | --- |
| `sequence_id`, `source_record_group` | Segment and grouping IDs used for matching and bootstrap |
| `scenario`, `reader`, `repeat`, `outer_fold`, `model` | Run identifiers. The reader is empty for Scenario A. |
| `y_true`, `y_pred` | Observed and predicted disagreement |
| `D_high` | Binary high-disagreement label from the outer training cutoff. Ties at the cutoff are positive. |
| `y_score` | Ranking score for average precision. Defaults to `y_pred`. |
| `target`, `seed` | Target column name and fold seed |

The shared column order is `MODEL_PREDICTION_COLUMNS`. Use one prediction per segment per scenario, reader, model, and repetition in a full run. For Scenario B, pass `reader="doctor1"` and `target="D_B_doctor1"`, or the corresponding values for doctor 2 or 3. The adapter can use only the designated first reader's score in addition to the signals. Store classification probabilities and strategy scores in clearly named extra columns when the relevant model provides them.
