"""Stage 7: Random Forest disagreement regression."""

import argparse
from pathlib import Path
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


def run_nested_cv(
    X, y, folds, threads, grid,
    output_path=None,
    resume=False,
    *,
    scenario="A",
    reader="",
    target="D_SD",
):

    if __package__:
        from .experiment_utils import (
            build_manifest,
            collect_source_paths,
            initialize_experiment,
            save_fold_checkpoint,
            load_fold_checkpoint,
            atomic_write_json,
            atomic_write_csv,
            utc_now,
        )
        from .split_data import DEFAULT_PATH
    else:
        from experiment_utils import (
            build_manifest,
            collect_source_paths,
            initialize_experiment,
            save_fold_checkpoint,
            load_fold_checkpoint,
            atomic_write_json,
            atomic_write_csv,
            utc_now,
        )
        from split_data import DEFAULT_PATH

    if scenario == "A":
        if reader != "" or target != "D_SD":
            raise ValueError("Invalid Scenario A configuration")

        if X.shape[1] != 90:
            raise ValueError("Scenario A requires 90 features")

    elif scenario == "B":
        if reader not in ("doctor1", "doctor2", "doctor3"):
            raise ValueError("Invalid Scenario B reader")

        if target != f"D_B_{reader}":
            raise ValueError("Scenario B target mismatch")

        if X.shape[1] != 91:
            raise ValueError("Scenario B requires 91 features")

        if "known_reader_score" not in X.columns:
            raise ValueError("Missing known reader score")

        if y.name != target:
            raise ValueError("Scenario B target name mismatch")

    else:
        raise ValueError(f"Invalid scenario: {scenario}")

    if output_path is None:
        output_path = (
            OUTPUT_PATH
            if scenario == "A"
            else OUTPUT_PATH.parent / f"random_forest_B_{reader}"
        )

    output_path = Path(output_path)

    input_paths = {
        "workbook": DEFAULT_PATH,
        "features": ROOT / "data/processed/features.csv",
        "folds": ROOT / "results/folds.csv",
        "targets": ROOT / "results/targets.csv",
        "config": CONFIG_PATH,
        "stage6_manifest": ROOT / "results/stage-6/run.json",
        **collect_source_paths(ROOT),
    }

    import hashlib

    digest = hashlib.sha256()

    for table in (X, y, folds):
        digest.update(
            table.to_csv(index=True).encode("utf-8")
        )

    input_fingerprint = digest.hexdigest()

    manifest = build_manifest(
        root=ROOT,
        model=MODEL_NAME,
        scenario=scenario,
        reader=reader,
        target=target,
        settings={
            "threads": threads,
            "device": "cpu",
            "grid": grid,
            "grid_size": len(grid),
            "modeling_input_sha256": input_fingerprint,
            "sample_count": len(y),
            "feature_count": X.shape[1],
            "selection_metric": "inner_mae",
            "imputation": "median",
            "variance_threshold": 0.0,
        },
        input_paths=input_paths,
    )

    manifest = initialize_experiment(
        output_path,
        manifest,
        resume=resume,
    )

    manifest["status"] = "running"

    atomic_write_json(
        output_path / "run.json",
        manifest,
    )


    config = json.loads(CONFIG_PATH.read_text())

    search_records = []
    importance_records = []
    settings_records = []

    targets = (
        folds[["sequence_id", "source_record_group"]]
        .drop_duplicates()
        .copy()
    )

    targets[target] = targets["sequence_id"].map(y)

    def fit_fold(fold):

        metadata = {
            "scenario": scenario,
            "reader": reader,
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
            "target": target,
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

    all_tables = {
        "predictions.csv.gz": [],
        "fold_metrics.csv": [],
        "model_settings.csv": [],
        "parameter_search.csv": [],
        "feature_importance.csv": [],
    }

    fold_pairs = sorted(
        folds.groupby(["repeat", "outer_fold"]).groups
    )

    assert len(fold_pairs) == 15

    for repeat, outer_fold in fold_pairs:

        checkpoint = load_fold_checkpoint(
            output_path,
            repeat,
            outer_fold,
        )

        if checkpoint is not None:

            print(
                f"Repeat {repeat}, Outer {outer_fold}: "
                "checkpoint loaded",
                flush=True,
            )

        else:

            search_records.clear()
            importance_records.clear()
            settings_records.clear()

            pred_df, metrics_df = run_grouped_model(
                folds,
                targets,
                fit_fold,
                model=MODEL_NAME,
                scenario=scenario,
                reader=reader,
                target=target,
                high_quantile=config["high_quantile"],
                only_folds={(repeat, outer_fold)},
            )

            settings_df = pd.DataFrame(
                settings_records
            )

            metrics_df = metrics_df.merge(
                settings_df,
                on=[
                    "scenario", "reader", "model",
                    "repeat", "outer_fold",
                    "seed", "target",
                ],
                validate="one_to_one",
            )

            checkpoint = {
                "predictions.csv.gz": pred_df,
                "fold_metrics.csv": metrics_df,
                "model_settings.csv": settings_df,
                "parameter_search.csv": pd.DataFrame(
                    search_records
                ),
                "feature_importance.csv": pd.DataFrame(
                    importance_records
                ),
            }

            save_fold_checkpoint(
                output_path,
                repeat,
                outer_fold,
                checkpoint,
            )

            print(
                f"Repeat {repeat}, Outer {outer_fold}: "
                "checkpoint saved",
                flush=True,
            )

        if set(checkpoint) != set(all_tables):
            raise ValueError(
                "Checkpoint table schema mismatch"
            )

        expected = folds.loc[
            folds["repeat"].eq(repeat)
            & folds["outer_fold"].eq(outer_fold)
            & folds["outer_role"].eq("test"),
            "sequence_id",
        ]

        predictions = checkpoint["predictions.csv.gz"]

        assert list(predictions.columns) == MODEL_PREDICTION_COLUMNS
        assert predictions["sequence_id"].is_unique
        assert set(predictions["sequence_id"]) == set(expected)

        for name, table in checkpoint.items():

            assert not table.empty
            assert table["repeat"].eq(repeat).all()
            assert table["outer_fold"].eq(outer_fold).all()

            if not table["scenario"].eq(scenario).all():
                raise ValueError("Checkpoint scenario mismatch")

            if not table["reader"].fillna("").eq(reader).all():
                raise ValueError("Checkpoint reader mismatch")

            if not table["model"].eq(MODEL_NAME).all():
                raise ValueError("Checkpoint model mismatch")

            if "target" in table.columns:
                if not table["target"].eq(target).all():
                    raise ValueError("Checkpoint target mismatch")

            all_tables[name].append(table)

        manifest["completed_folds"] = len(
            all_tables["fold_metrics.csv"]
        )

        atomic_write_json(
            output_path / "run.json",
            manifest,
        )

    results = {
        name: pd.concat(tables, ignore_index=True)
        for name, tables in all_tables.items()
    }

    pred_df = results["predictions.csv.gz"]
    metrics_df = results["fold_metrics.csv"]

    assert len(pred_df) == len(y) * 3
    assert len(metrics_df) == 15

    assert not pred_df.duplicated(
        ["sequence_id", "repeat"]
    ).any()

    for name, table in results.items():

        atomic_write_csv(
            output_path / name,
            table,
        )

    summary = metrics_df[
        ["mae", "rmse", "spearman", "pr_auc_ap"]
    ].agg(["mean", "std", "count"])

    atomic_write_csv(
        output_path / "model_summary.csv",
        summary.rename_axis("statistic").reset_index(),
    )

    manifest["status"] = "completed"
    manifest["completed_at"] = utc_now()
    manifest["completed_folds"] = 15
    manifest["prediction_rows"] = len(pred_df)

    manifest["fit_predict_seconds"] = float(
        metrics_df["fit_predict_seconds"].sum()
    )

    atomic_write_json(
        output_path / "run.json",
        manifest,
    )

    print("\n--- FINAL RF SUMMARY ---")
    print(summary)
    print("Saved:", output_path)
    print("RANDOM FOREST NESTED CV: COMPLETE")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=("A", "B"),
        default="A",
    )

    parser.add_argument(
        "--reader",
        choices=("doctor1", "doctor2", "doctor3"),
        default=None,
    )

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

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if args.resume and not args.full:
        parser.error("--resume requires --full")


    if args.threads < 1:
        parser.error("--threads must be positive")

    if args.scenario == "A" and args.reader is not None:
        parser.error("--reader is only valid for Scenario B")

    if args.scenario == "B" and args.reader is None:
        parser.error("Scenario B requires --reader")

    scenario = args.scenario
    reader = args.reader or ""
    target = (
        "D_SD"
        if scenario == "A"
        else f"D_B_{reader}"
    )

    verify_input_hashes()

    if scenario == "A":
        X, y, folds = load_modeling_inputs()

    else:
        if not __package__:
            import sys
            sys.path.insert(0, str(ROOT))

        from src.prepare_scenario_b_dataset import (
            load_scenario_b_inputs,
        )

        X, y, folds = load_scenario_b_inputs(reader)

    output_path = args.output

    if output_path is None:
        output_path = (
            OUTPUT_PATH
            if scenario == "A"
            else OUTPUT_PATH.parent / f"random_forest_B_{reader}"
        )

    print("Scenario:", scenario)
    print("Reader:", reader or "(none)")
    print("Target:", target)
    print("Output:", output_path)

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
            output_path=output_path,
            resume=args.resume,
            scenario=scenario,
            reader=reader,
            target=target,
        )


if __name__ == "__main__":
    main()
