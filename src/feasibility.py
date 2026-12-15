"""Run the Scenario A feasibility comparison on the shared nested group folds."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from xgboost import XGBRegressor

if __package__:
    from .split_data import DEFAULT_PATH, FOLDS_PATH, KEYS, ROOT, validate_folds
    from .train import PREDICTION_COLUMNS, align_by_sequence, select_signal_features
else:
    from split_data import DEFAULT_PATH, FOLDS_PATH, KEYS, ROOT, validate_folds
    from train import PREDICTION_COLUMNS, align_by_sequence, select_signal_features


DEFAULT_CONFIG = ROOT / "config" / "feasibility.json"
TARGET_COLUMNS = ["D_SD", "doctoravg"]


def load_inputs(workbook, folds_path, targets_path, features_path, config):
    """Return the validated fold table, target table and signal-only input matrix."""
    segments = pd.read_excel(workbook, usecols=KEYS)
    if segments[KEYS].isna().any().any() or segments[KEYS[0]].duplicated().any():
        raise ValueError("Workbook must have unique sequence IDs and complete group IDs")
    if (len(segments), segments[KEYS[1]].nunique()) != (3701, 1357):
        raise ValueError("Unexpected number of CTG segments or source groups")
    folds = pd.read_csv(folds_path, dtype={"inner_fold": "Int64"})
    validate_folds(folds, segments)
    targets = align_by_sequence(segments, pd.read_csv(targets_path)).set_index(KEYS[0])[TARGET_COLUMNS]
    targets = targets.astype(float)
    if not np.isfinite(targets.to_numpy()).all() or (targets["D_SD"] < 0).any():
        raise ValueError("Targets must be finite and D_SD must be nonnegative")

    features = align_by_sequence(segments, pd.read_csv(features_path))
    columns = config["feature_columns"]
    quality = config["quality_columns"]
    if not quality or len(set(quality)) != len(quality) or not set(quality) <= set(columns):
        raise ValueError("Quality features must be a nonempty subset of the signal features")
    return folds, targets, select_signal_features(features, columns)


def make_xgb(params, config, seed, trees, threads, early_stopping=None):
    """Build an estimator with settings shared across training partitions."""
    return XGBRegressor(
        **params, n_estimators=trees, early_stopping_rounds=early_stopping,
        subsample=config["subsample"], max_bin=config["max_bin"],
        objective="reg:squarederror", eval_metric="mae", tree_method="hist",
        random_state=seed, n_jobs=threads,
    )


def tune_xgb(train_x, train_y, inner_folds, grid, config, seed, threads):
    """Select settings and stopping rounds exclusively within outer training data."""
    best_loss = float("inf")
    for params in grid:
        losses, rounds = [], []
        for inner in sorted(inner_folds.unique()):
            valid = inner_folds.eq(inner)
            inner_x, valid_x = train_x.loc[~valid], train_x.loc[valid]
            inner_y, valid_y = train_y.loc[~valid], train_y.loc[valid]
            model = make_xgb(params, config, seed, config["max_trees"], threads, config["early_stopping_rounds"])
            model.fit(inner_x, inner_y, eval_set=[(valid_x, valid_y)], verbose=False)
            losses.append(mean_absolute_error(valid_y, model.predict(valid_x)))
            rounds.append(model.best_iteration + 1)
        loss = float(np.mean(losses))
        if loss < best_loss:
            best_loss = loss
            best_params = params
            best_rounds = int(np.median(rounds))
    return best_params, best_rounds, best_loss


def predict_k2(train_x, test_x, train_targets, inner_folds, config, seed, threads):
    """Fit the quadratic on inner out-of-fold mean-score predictions."""
    params = config["pilot"]
    trees = config["k2_trees"]
    oof = pd.Series(index=train_x.index, dtype=float)
    for inner in sorted(inner_folds.unique()):
        valid = inner_folds.eq(inner)
        estimator = make_xgb(params, config, seed, trees, threads)
        estimator.fit(train_x.loc[~valid], train_targets.loc[~valid, "doctoravg"])
        oof.loc[valid] = estimator.predict(train_x.loc[valid])
    if oof.isna().any():
        raise ValueError("Incomplete K2 out-of-fold mean-score predictions")
    quadratic = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
    quadratic.fit(oof.to_numpy()[:, None], train_targets["D_SD"])
    mean_model = make_xgb(params, config, seed, trees, threads)
    mean_model.fit(train_x, train_targets["doctoravg"])
    predicted_mean = mean_model.predict(test_x)
    return quadratic.predict(predicted_mean[:, None]), predicted_mean


def score_predictions(y, high, prediction):
    """Compute fold regression scores and average precision for high disagreement."""
    varying = len(np.unique(prediction)) > 1 and len(np.unique(y)) > 1
    return {
        "mae": mean_absolute_error(y, prediction),
        "rmse": root_mean_squared_error(y, prediction),
        "spearman": spearmanr(y, prediction).statistic if varying else np.nan,
        "pr_auc_ap": average_precision_score(high, prediction) if len(np.unique(high)) == 2 else np.nan,
    }


def run_feasibility(folds, targets, features, config, threads, tune):
    """Return matched outer predictions and per-model outer-fold metrics and settings."""
    grid = [config["pilot"]]
    if tune:
        grid = [dict(learning_rate=rate, max_depth=depth)
                for rate, depth in product(config["learning_rates"], config["max_depths"])]
    predictions, records = [], []
    for (repeat, outer_fold), fold in folds.groupby(["repeat", "outer_fold"]):
        seed = int(fold["seed"].iloc[0])
        train = fold.loc[fold["outer_role"].eq("train")].set_index(KEYS[0])
        test = fold.loc[fold["outer_role"].eq("test")].set_index(KEYS[0])
        train_x, test_x = features.loc[train.index], features.loc[test.index]
        train_y, test_y = targets.loc[train.index], targets.loc[test.index]
        cutoff = train_y["D_SD"].quantile(config["high_quantile"])
        high = test_y["D_SD"].ge(cutoff).astype(int)

        for name in config["models"]:
            start = perf_counter()
            params, trees, inner_mae = {}, None, None
            predicted_mean = np.full(len(test), np.nan)
            if name == "K0":
                prediction = np.full(len(test), train_y["D_SD"].mean())
            elif name == "K2":
                params, trees = config["pilot"], config["k2_trees"]
                prediction, predicted_mean = predict_k2(
                    train_x, test_x, train_y, train["inner_fold"], config, seed, threads
                )
            elif name == "K3":
                quadratic = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
                quadratic.fit(train_y[["doctoravg"]], train_y["D_SD"])
                prediction = quadratic.predict(test_y[["doctoravg"]])
            elif name in {"K1", "M1"}:
                columns = config["quality_columns"] if name == "K1" else config["feature_columns"]
                params, trees, inner_mae = tune_xgb(
                    train_x[columns], train_y["D_SD"], train["inner_fold"], grid, config, seed, threads
                )
                model = make_xgb(params, config, seed, trees, threads)
                model.fit(train_x[columns], train_y["D_SD"])
                prediction = model.predict(test_x[columns])
            else:
                raise ValueError(f"Unknown feasibility model {name}")

            elapsed = perf_counter() - start
            predictions.append(test.reset_index().assign(
                scenario="A", reader="", model=name, y_true=test_y["D_SD"].to_numpy(),
                y_pred=prediction, D_high=high.to_numpy(), y_score=prediction,
                target="D_SD", predicted_doctoravg=np.asarray(predicted_mean, dtype=float),
            ))
            records.append(dict(
                scenario="A", target="D_SD", repeat=repeat, outer_fold=outer_fold, seed=seed, model=name,
                train_size=len(train), test_size=len(test), cutoff=cutoff, trees=trees, inner_mae=inner_mae,
                settings=json.dumps(params, sort_keys=True), fit_predict_seconds=elapsed,
                **score_predictions(test_y["D_SD"], high, prediction),
            ))
        print(f"Completed repeat {repeat}, outer fold {outer_fold}", flush=True)

    columns = [*PREDICTION_COLUMNS, "y_score", "target", "seed", "predicted_doctoravg"]
    return pd.concat(predictions, ignore_index=True)[columns], pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--targets", type=Path, default=ROOT / "results" / "targets.csv")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "stage-6")
    parser.add_argument("--feature-commit", help="Commit that supplied the feature table")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tune", action="store_true", help="Use the full pre-specified inner grid for K1 and M1")
    parser.add_argument("--check-only", action="store_true", help="Verify shared input alignment without fitting models")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    folds, targets, features = load_inputs(args.workbook, args.folds, args.targets, args.features, config)
    print(f"Aligned {len(targets):,} segments, {len(folds):,} fold rows and {features.shape[1]} signal features", flush=True)
    if args.check_only:
        return
    predictions, metrics = run_feasibility(folds, targets, features, config, args.threads, args.tune)
    metrics_columns = ["mae", "rmse", "spearman", "pr_auc_ap"]
    summary = metrics.groupby("model", sort=False)[metrics_columns].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output / "predictions.csv.gz", index=False, lineterminator="\n",
                       compression={"method": "gzip", "mtime": 0})
    metrics.to_csv(args.output / "fold_metrics.csv", index=False, lineterminator="\n")
    summary.to_csv(args.output / "model_summary.csv", lineterminator="\n")
    inputs = {name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
              for name in ("workbook", "folds", "targets", "features", "config")}
    run = dict(feature_commit=args.feature_commit, hashes=inputs, full_grid=args.tune, threads=args.threads)
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
