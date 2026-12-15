"""Stage 7: Random Forest disagreement regression."""

import argparse
import json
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
    from .train import MODEL_PREDICTION_COLUMNS, run_grouped_model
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
    from train import MODEL_PREDICTION_COLUMNS, run_grouped_model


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

    search_records = []
    importance_records = []
    settings_records = []

    targets = (
        folds[["sequence_id", "source_record_group"]]
        .drop_duplicates()
        .copy()
    )

    targets["D_SD"] = targets["sequence_id"].map(y)

    def fit_fold(fold):

        metadata = {
            "scenario": "A",
            "reader": "",
            "model": MODEL_NAME,
            "repeat": fold.repeat,
            "outer_fold": fold.outer_fold,
            "seed": fold.seed,
        }

        start = perf_counter()

        outer_train = pd.DataFrame({
            "inner_fold": fold.inner_folds,
            "source_record_group": (
                targets.set_index("sequence_id")
                .loc[fold.train_y.index, "source_record_group"]
            ),
        }, index=fold.train_y.index)

        params, inner_mae, search = tune_model(
            X,
            fold.train_y,
            outer_train,
            grid,
            fold.seed,
            threads,
        )

        for record in search:
            search_records.append({
                **metadata,
                **record,
            })

        model = build_model(
            params,
            fold.seed,
            threads,
        )

        model.fit(
            X.loc[fold.train_y.index],
            fold.train_y,
        )

        prediction = model.predict(
            X.loc[fold.test_ids]
        )

        selected = model.named_steps[
            "constant_filter"
        ].get_support()

        elapsed = perf_counter() - start

        settings_records.append({
            **metadata,
            "target": "D_SD",
            "trees": params["n_estimators"],
            "inner_mae": inner_mae,
            "settings": json.dumps(params),
            "selected_features": int(selected.sum()),
            "adapter_seconds": elapsed,
        })

        importance = model.named_steps[
            "regressor"
        ].feature_importances_

        for feature, value in zip(
            X.columns[selected],
            importance,
        ):
            importance_records.append({
                **metadata,
                "feature": feature,
                "importance": float(value),
            })

        print(
            f"Repeat {fold.repeat}, "
            f"Outer {fold.outer_fold}: "
            f"Inner MAE={inner_mae:.4f}, "
            f"seconds={elapsed:.2f}",
            flush=True,
        )

        return pd.DataFrame(
            {"y_pred": prediction},
            index=fold.test_ids,
        )

    pred_df, metrics_df = run_grouped_model(
        folds,
        targets,
        fit_fold,
        model=MODEL_NAME,
        scenario="A",
        reader="",
        target="D_SD",
        high_quantile=config["high_quantile"],
    )

    assert list(pred_df.columns) == MODEL_PREDICTION_COLUMNS
    assert len(pred_df) == 3701 * 3

    assert not pred_df.duplicated(
        ["sequence_id", "repeat"]
    ).any()

    assert len(metrics_df) == 15

    settings_df = pd.DataFrame(settings_records)

    metrics_df = metrics_df.merge(
        settings_df,
        on=[
            "scenario", "reader", "model",
            "repeat", "outer_fold", "seed", "target",
        ],
        validate="one_to_one",
    )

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

    settings_df.to_csv(
        OUTPUT_PATH / "model_settings.csv",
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
