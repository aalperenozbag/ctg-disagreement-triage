"""Run the Scenario A K0 baseline on the shared outer folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .split_data import DEFAULT_PATH, FOLDS_PATH, KEYS, ROOT, validate_folds
else:
    from split_data import DEFAULT_PATH, FOLDS_PATH, KEYS, ROOT, validate_folds


SCORES = ["doctor1", "doctor2", "doctor3"]
PREDICTION_COLUMNS = [*KEYS, "scenario", "reader", "repeat", "outer_fold", "model", "y_true", "y_pred", "D_high"]


def align_by_sequence(segments: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Align a team output to the workbook and verify exact segment coverage."""
    if table["sequence_id"].isna().any() or table["sequence_id"].duplicated().any():
        raise ValueError("Team output must have unique, complete sequence_id values")
    if set(table["sequence_id"]) != set(segments["sequence_id"]):
        raise ValueError("Team output sequence_id coverage differs from the workbook")
    aligned = table.set_index("sequence_id").loc[segments["sequence_id"]].reset_index()
    if KEYS[1] in aligned and not aligned[KEYS[1]].equals(segments[KEYS[1]]):
        raise ValueError("Team output source recording groups differ from the workbook")
    return aligned


def select_signal_features(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select the exact reviewed Scenario A inputs, with sequence IDs as the row index."""
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Signal features must be a nonempty list of distinct columns")
    if any(not name.startswith(("fhr_", "ua_", "afm_")) for name in columns):
        raise ValueError("Only named FHR, UA or AFM signal features can enter Scenario A")
    features = table.set_index(KEYS[0])
    unexpected = set(features) - set(columns) - {KEYS[1]}
    missing = set(columns) - set(features)
    if unexpected or missing:
        raise ValueError(f"Feature schema mismatch. Unexpected: {sorted(unexpected)}. Missing: {sorted(missing)}")
    matrix = features[columns].astype(float)
    if np.isinf(matrix.to_numpy()).any():
        raise ValueError("Signal features must contain finite values or missing values")
    return matrix


def fit_predict(estimator, train_features, train_target, test_features):
    """Fit preprocessing and a regressor on one training partition only."""
    pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), estimator)
    return pipeline.fit(train_features, train_target).predict(test_features)


def predict_k0(folds: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    joined = folds.merge(targets[["sequence_id", "D_SD"]], on="sequence_id", validate="many_to_one")
    predictions = []
    for _, fold in joined.groupby(["repeat", "outer_fold"]):
        train = fold.loc[fold["outer_role"].eq("train"), "D_SD"]
        test = fold.loc[fold["outer_role"].eq("test")]
        cutoff = train.quantile(0.8)
        # A constant input lets K0 share the training API without using signal features.
        prediction = fit_predict(
            DummyRegressor(strategy="mean"), np.zeros((len(train), 1)), train, np.zeros((len(test), 1))
        )
        predictions.append(test.assign(
            scenario="A", reader="", model="K0", y_true=test["D_SD"],
            y_pred=prediction, D_high=test["D_SD"].ge(cutoff).astype(int),
        ))
    return pd.concat(predictions, ignore_index=True)[PREDICTION_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--targets", type=Path, help="Shared targets CSV with sequence_id and D_SD")
    parser.add_argument("--features", type=Path, help="Shared features CSV to verify sequence_id coverage")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "preds_k0.csv")
    args = parser.parse_args()

    source = pd.read_excel(args.workbook, usecols=KEYS if args.targets else KEYS + SCORES)
    if source[KEYS].isna().any().any() or source["sequence_id"].duplicated().any():
        raise ValueError("Workbook must have unique segment IDs and complete group IDs")
    folds = pd.read_csv(args.folds, dtype={"inner_fold": "Int64"})
    validate_folds(folds, source)
    if args.targets:
        targets = align_by_sequence(source, pd.read_csv(args.targets))
    else:
        if not np.isfinite(source[SCORES].to_numpy(dtype=float)).all():
            raise ValueError("All three expert scores are required for the K0 smoke test")
        targets = source.assign(D_SD=source[SCORES].std(axis=1, ddof=1))
    target = targets["D_SD"].to_numpy(dtype=float)
    if not np.isfinite(target).all() or (target < 0).any():
        raise ValueError("D_SD must contain finite, nonnegative values for every segment")
    targets["D_SD"] = target
    if args.features:
        align_by_sequence(source, pd.read_csv(args.features, usecols=lambda column: column in KEYS))

    predictions = predict_k0(folds, targets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Saved {len(predictions):,} held-out K0 predictions to {args.output}")


if __name__ == "__main__":
    main()
