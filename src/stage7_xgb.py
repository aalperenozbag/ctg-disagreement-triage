"""Stage 7 grouped direct XGBoost and five-seed mean-score controls."""
import argparse
import hashlib
import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb

from .feasibility import make_xgb, tune_xgb
from .prepare_modeling_dataset import (
    CONFIG_PATH, DEFAULT_PATH, FEATURES_PATH, FOLDS_PATH, ROOT, TARGETS_PATH,
    load_modeling_inputs, verify_input_hashes,
)
from .train import SCORES, run_grouped_model

OUT = ROOT / "results/2026-12-16/alperen-stage7"
FOLD = ["repeat", "outer_fold"]
MEMBERS = [f"mean_seed_{i}" for i in range(5)]


def s1_score(predicted_mean, training_median):
    """Rank predictions by proximity to the outer training doctoravg median."""
    return -(predicted_mean - training_median).abs()


def rotation(signals, targets, reader):
    """Build inputs for one rotation without exposing any other score."""
    if reader not in ["", *SCORES] or not signals.columns.str.startswith(("fhr_", "ua_", "afm_")).all():
        raise ValueError("Expected reviewed signals and a valid first reader")
    if not signals.index.is_unique or set(signals.index) != set(targets.index):
        raise ValueError("Mismatched segment IDs")
    scores = targets.loc[signals.index, SCORES]
    if not np.isfinite(scores).all().all():
        raise ValueError("Nonfinite reader scores")
    if not reader:
        return signals, "D_SD", scores.std(axis=1, ddof=1)
    first = scores[reader]
    truth = scores.drop(columns=reader).sub(first, axis=0).abs().mean(axis=1)
    return signals.assign(**{reader: first}), f"D_B_{reader}", truth


def fit_models(fold, X, means, config, threads):
    start = perf_counter()
    train = X.loc[fold.train_y.index]
    test = X.loc[fold.test_ids]
    grid = [dict(learning_rate=r, max_depth=d)
            for r, d in product(config["learning_rates"], config["max_depths"])]
    params, trees, loss = tune_xgb(train, fold.train_y, fold.inner_folds, grid,
                                   config, fold.seed, threads)
    direct = make_xgb(params, config, fold.seed, trees, threads)
    direct.fit(train, fold.train_y)
    prediction = direct.predict(test)
    elapsed = perf_counter() - start

    seeds = list(range(fold.seed, fold.seed + 5))
    controls = pd.DataFrame(index=test.index)
    train_means = means.loc[train.index]
    if not np.isfinite(train_means).all():
        raise ValueError("Nonfinite training doctoravg")
    for name, seed in zip(MEMBERS, seeds):
        reg = make_xgb(config["pilot"], config, seed, config["k2_trees"], threads)
        reg.fit(train, train_means)
        controls[name] = reg.predict(test).astype(float)
    controls["predicted_doctoravg"] = controls[MEMBERS].mean(axis=1)
    controls["S1"] = s1_score(controls.predicted_doctoravg, train_means.median())
    controls["S2"] = controls[MEMBERS].var(axis=1, ddof=1)
    controls["S3"] = test[["fhr_missing_ratio", "ua_missing_ratio"]].mean(axis=1, skipna=False) * 100
    controls["S4"] = controls["y_pred"] = prediction
    if not np.isfinite(controls).all().all():
        raise ValueError("Missing or invalid control")
    settings = dict(settings=json.dumps(params, sort_keys=True), trees=trees, inner_mae=loss,
                    ensemble_seeds=json.dumps(seeds), direct_seconds=elapsed,
                    ensemble_seconds=perf_counter() - start - elapsed)
    return controls, settings, direct


def run_rotation(reader, signals, targets, folds, config, threads, output, pilot):
    scenario = "B" if reader else "A"
    path = output / (f"B-{reader}" if reader else "A")
    path.mkdir(parents=True, exist_ok=True)
    indexed = targets.set_index("sequence_id")
    X, target, expected = rotation(signals, indexed, reader)
    np.testing.assert_allclose(indexed.loc[X.index, target], expected, atol=1e-10)
    means = indexed.doctoravg
    np.testing.assert_allclose(means, indexed[SCORES].mean(axis=1))
    settings, extras = [], []

    def fit(fold):
        rows, params, model = fit_models(fold, X, means, config, threads)
        tag = f"r{fold.repeat}-f{fold.outer_fold}"
        model.save_model(path / f"{tag}.ubj")
        rows.to_csv(path / f"{tag}.csv", index=True)
        settings.append(dict(repeat=fold.repeat, outer_fold=fold.outer_fold, **params))
        extras.append(rows.drop(columns="y_pred").reset_index().assign(
            repeat=fold.repeat, outer_fold=fold.outer_fold))
        print(path.name, tag, params["trees"], "trees", flush=True)
        return rows[["y_pred"]]

    pred, metrics = run_grouped_model(
        folds, targets, fit, model="XGBoost", scenario=scenario, reader=reader,
        target=target, high_quantile=config["high_quantile"], only_folds={(1, 1)} if pilot else None)
    pred = pred.merge(pd.concat(extras), on=FOLD + ["sequence_id"], validate="1:1")
    metrics = metrics.merge(pd.DataFrame(settings), on=FOLD, validate="1:1")
    if not pilot and (len(metrics) != 15 or len(pred) != 3 * len(X)):
        raise ValueError("Incomplete rotation")
    pred.to_csv(path / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    metrics.to_csv(path / "fold_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.jobs, args.threads) < 1:
        parser.error("Positive jobs and threads required")
    verify_input_hashes()
    X, _, folds = load_modeling_inputs()
    targets = pd.read_csv(TARGETS_PATH)
    config = json.loads(CONFIG_PATH.read_text())
    output = args.output or (OUT.with_name(OUT.name + "-pilot") if args.pilot else OUT)
    output.mkdir(parents=True, exist_ok=False)
    files = [DEFAULT_PATH, FOLDS_PATH, TARGETS_PATH, CONFIG_PATH, FEATURES_PATH, Path(__file__)]
    manifest = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    python=platform.python_version(), xgboost=xgb.__version__, config=config,
                    pilot=args.pilot, jobs=args.jobs, threads=args.threads, complete=False,
                    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    record = output / "run.json"
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_rotation, r, X, targets, folds, config, args.threads, output, args.pilot)
                for r in ["", *SCORES]]
        for job in jobs:
            job.result()
    manifest["complete"] = True
    record.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
