"""Stage 7: Random Forest disagreement regression."""

import argparse
import json
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

if __package__:
    from .prepare_modeling_dataset import (
        ROOT,
        CONFIG_PATH,
        verify_input_hashes,
        load_modeling_inputs,
        get_outer_fold,
        get_inner_fold,
    )
    from .evaluation_metrics import score_predictions
    from .train import PREDICTION_COLUMNS
else:
    from prepare_modeling_dataset import (
        ROOT,
        CONFIG_PATH,
        verify_input_hashes,
        load_modeling_inputs,
        get_outer_fold,
        get_inner_fold,
    )
    from evaluation_metrics import score_predictions
    from train import PREDICTION_COLUMNS


MODEL_NAME = "RF"

OUTPUT_PATH = ROOT / "results/stage-7/random_forest"

PILOT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_leaf": 5,
}


def build_model(params, seed, threads):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
        (
            "constant_filter",
            VarianceThreshold(threshold=0.0),
        ),
        (
            "regressor",
            RandomForestRegressor(
                **params,
                random_state=seed,
                n_jobs=threads,
            ),
        ),
    ])


def parameter_grid():

    combinations = [
        (300, 4, 5),
        (300, 8, 20),
        (300, 16, 1),
        (300, None, 5),

        (500, 4, 20),
        (500, 8, 1),
        (500, 16, 5),
        (500, None, 1),

        (800, 4, 1),
        (800, 8, 5),
        (800, 16, 20),
        (800, None, 20),
    ]

    return [
        {
            "n_estimators": trees,
            "max_depth": depth,
            "min_samples_leaf": leaf,
        }
        for trees, depth, leaf in combinations
    ]


def tune_model(X, y, outer_train, grid, seed, threads):

    best_params = None
    best_mae = float("inf")
    search_records = []

    for params in grid:

        losses = []

        for inner_fold in (1, 2, 3):

            train, validation = get_inner_fold(
                outer_train,
                inner_fold,
            )

            model = build_model(
                params,
                seed,
                threads,
            )

            model.fit(
                X.loc[train.index],
                y.loc[train.index],
            )

            prediction = model.predict(
                X.loc[validation.index]
            )

            loss = mean_absolute_error(
                y.loc[validation.index],
                prediction,
            )

            losses.append(float(loss))

        mean_loss = float(np.mean(losses))

        search_records.append({
            **params,
            "inner_mae": mean_loss,
        })

        if mean_loss < best_mae:
            best_mae = mean_loss
            best_params = params.copy()

    return best_params, best_mae, search_records


def run_pilot(X, y, folds, threads):

    print("\n--- RANDOM FOREST CPU PILOT ---")

    outer_train, _ = get_outer_fold(
        folds, 1, 1
    )

    train, validation = get_inner_fold(
        outer_train, 1
    )

    seed = int(outer_train["seed"].iloc[0])

    model = build_model(
        PILOT_PARAMS,
        seed,
        threads,
    )

    print("Training samples:", len(train))
    print("Validation samples:", len(validation))
    print("Input features:", X.shape[1])
    print("Threads:", threads)
    print("Parameters:", PILOT_PARAMS)

    start = perf_counter()

    model.fit(
        X.loc[train.index],
        y.loc[train.index],
    )

    fit_seconds = perf_counter() - start

    start = perf_counter()

    prediction = model.predict(
        X.loc[validation.index]
    )

    predict_seconds = perf_counter() - start

    config = json.loads(CONFIG_PATH.read_text())

    cutoff = float(
        y.loc[train.index].quantile(
            config["high_quantile"]
        )
    )

    high = (
        y.loc[validation.index] >= cutoff
    ).astype(int)

    metrics = score_predictions(
        y.loc[validation.index],
        high,
        prediction,
    )

    selected = model.named_steps[
        "constant_filter"
    ].get_support()

    print("\n--- PILOT RESULTS ---")
    print("Selected features:", int(selected.sum()))
    print("Removed features:", int((~selected).sum()))

    print(
        "Removed columns:",
        X.columns[~selected].tolist(),
    )

    print("Fit seconds:", round(fit_seconds, 4))
    print("Predict seconds:", round(predict_seconds, 4))

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    print("Outer test used: NO")
    print("RANDOM FOREST PILOT: COMPLETE")


def run_nested_cv(X, y, folds, threads, grid):

    config = json.loads(CONFIG_PATH.read_text())

    predictions = []
    metrics_records = []
    search_records = []
    importance_records = []

    for repeat in (1, 2, 3):

        for outer_fold in (1, 2, 3, 4, 5):

            start = perf_counter()

            train, test = get_outer_fold(
                folds,
                repeat,
                outer_fold,
            )

            seed = int(train["seed"].iloc[0])

            params, inner_mae, search = tune_model(
                X,
                y,
                train,
                grid,
                seed,
                threads,
            )

            for record in search:

                search_records.append({
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    **record,
                })

            model = build_model(
                params,
                seed,
                threads,
            )

            model.fit(
                X.loc[train.index],
                y.loc[train.index],
            )

            prediction = model.predict(
                X.loc[test.index]
            )

            cutoff = float(
                y.loc[train.index].quantile(
                    config["high_quantile"]
                )
            )

            high = (
                y.loc[test.index] >= cutoff
            ).astype(int)

            scores = score_predictions(
                y.loc[test.index],
                high,
                prediction,
            )

            elapsed = perf_counter() - start

            predictions.append(
                test.reset_index().assign(
                    scenario="A",
                    reader="",
                    model=MODEL_NAME,
                    y_true=y.loc[test.index].to_numpy(),
                    y_pred=prediction,
                    D_high=high.to_numpy(),
                    y_score=prediction,
                    target="D_SD",
                )
            )

            selected = model.named_steps[
                "constant_filter"
            ].get_support()

            metrics_records.append({
                "scenario": "A",
                "target": "D_SD",
                "model": MODEL_NAME,
                "repeat": repeat,
                "outer_fold": outer_fold,
                "seed": seed,
                "train_size": len(train),
                "test_size": len(test),
                "cutoff": cutoff,
                "trees": params["n_estimators"],
                "inner_mae": inner_mae,
                "settings": json.dumps(params),
                "selected_features": int(selected.sum()),
                "fit_predict_seconds": elapsed,
                **scores,
            })

            importance = model.named_steps[
                "regressor"
            ].feature_importances_

            for feature, value in zip(
                X.columns[selected],
                importance,
            ):

                importance_records.append({
                    "repeat": repeat,
                    "outer_fold": outer_fold,
                    "feature": feature,
                    "importance": float(value),
                })

            print(
                f"Repeat {repeat}, "
                f"Outer {outer_fold}: "
                f"MAE={scores['mae']:.4f}, "
                f"seconds={elapsed:.2f}",
                flush=True,
            )

    pred_df = pd.concat(
        predictions,
        ignore_index=True,
    )

    columns = [
        *PREDICTION_COLUMNS,
        "y_score",
        "target",
        "seed",
    ]

    pred_df = pred_df[columns]

    assert len(pred_df) == 3701 * 3

    assert not pred_df.duplicated(
        ["sequence_id", "repeat"]
    ).any()

    metrics_df = pd.DataFrame(metrics_records)

    assert len(metrics_df) == 15

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    pred_df.to_csv(
        OUTPUT_PATH / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    metrics_df.to_csv(
        OUTPUT_PATH / "fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(search_records).to_csv(
        OUTPUT_PATH / "parameter_search.csv",
        index=False,
    )

    pd.DataFrame(importance_records).to_csv(
        OUTPUT_PATH / "feature_importance.csv",
        index=False,
    )

    summary = metrics_df[
        ["mae", "rmse", "spearman", "pr_auc_ap"]
    ].agg(["mean", "std", "count"])

    summary.to_csv(
        OUTPUT_PATH / "model_summary.csv"
    )

    print("\n--- FINAL RF SUMMARY ---")
    print(summary)
    print("Saved:", OUTPUT_PATH)
    print("RANDOM FOREST NESTED CV: COMPLETE")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--check-only",
        action="store_true",
    )

    mode.add_argument(
        "--pilot",
        action="store_true",
    )

    mode.add_argument(
        "--full",
        action="store_true",
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be positive")

    verify_input_hashes()

    X, y, folds = load_modeling_inputs()

    if args.check_only:

        model = build_model(
            PILOT_PARAMS,
            seed=42,
            threads=args.threads,
        )

        print("\n--- RF CONFIGURATION ---")
        print(model)
        print("Grid size:", len(parameter_grid()))
        print("Feature matrix:", X.shape)
        print("Model training performed: NO")
        print("RANDOM FOREST CHECK: PASS")

    elif args.pilot:

        run_pilot(
            X, y, folds, args.threads
        )

    elif args.full:

        run_nested_cv(
            X,
            y,
            folds,
            args.threads,
            parameter_grid(),
        )


if __name__ == "__main__":
    main()
