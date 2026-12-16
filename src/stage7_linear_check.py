"""Independent B handoff check using the existing linear training functions.

These are integration outputs, separate from the model owner's submissions.
"""
from time import perf_counter

import numpy as np
import pandas as pd

from .mine_linear_models import fit_model, predict_model, tune_alpha
from .stage7_xgb import (FOLD, OUT, SCORES, TARGETS_PATH, load_modeling_inputs,
                         rotation, verify_input_hashes)
from .train import run_grouped_model

CHECK = OUT.with_name("alperen-linear-check")


def check_rotation(signals, targets, folds, reader, output):
    indexed = targets.set_index("sequence_id")
    X, target, truth = rotation(signals, indexed, reader)
    np.testing.assert_allclose(truth, indexed.loc[X.index, target], atol=1e-10)
    settings, predictions = [], []
    others = [r for r in SCORES if r != reader]

    def fit(fold):
        ids = fold.train_y.index
        train = X.loc[ids]
        test = X.loc[fold.test_ids]
        groups = indexed.loc[ids, "source_record_group"]
        scores = pd.DataFrame(index=fold.test_ids)
        for head in [*others, "D_high", target]:
            start = perf_counter()
            kind = "logistic" if head == "D_high" else "ridge"
            y = indexed.loc[ids, head] if head in others else fold.train_y
            alpha, _ = tune_alpha(kind, train, y, fold.inner_folds, groups, fold.seed)
            labels = (y >= fold.high_cutoff).astype(int) if kind == "logistic" else y
            fitted = fit_model(kind, alpha, fold.seed, train, labels)
            scores[head] = predict_model(fitted, kind, test)
            settings.append(dict(reader=reader, repeat=fold.repeat, outer_fold=fold.outer_fold,
                                 seed=fold.seed, head=head, alpha=alpha, cutoff=fold.high_cutoff,
                                 seconds=perf_counter()-start))
        scores["S5"] = scores[others].sub(test[reader], axis=0).abs().mean(axis=1)
        predictions.append(scores.rename(columns={r: "predicted_"+r for r in others})
                           .rename(columns={"D_high": "probability"}).drop(columns=target)
                           .reset_index().assign(repeat=fold.repeat, outer_fold=fold.outer_fold))
        return scores[[target]].rename(columns={target: "y_pred"})

    ridge, _ = run_grouped_model(folds, targets, fit, model="Ridge", scenario="B",
                                 reader=reader, target=target)
    extra = ridge.merge(pd.concat(predictions), on=FOLD + ["sequence_id"], validate="1:1")
    raters = extra.drop(columns="probability").assign(model="Ridge_Raters", y_pred=extra.S5, y_score=extra.S5)
    logistic = ridge.assign(model="Logistic", target="D_high", y_true=ridge.D_high,
                            y_pred=extra.probability, y_score=extra.probability, probability=extra.probability)
    output.mkdir(parents=True, exist_ok=False)
    pd.concat([ridge, raters, logistic]).to_csv(output / "predictions.csv.gz", index=False,
                                                compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(settings).to_csv(output / "settings.csv", index=False)


if __name__ == "__main__":
    verify_input_hashes()
    signals, _, folds = load_modeling_inputs()
    targets = pd.read_csv(TARGETS_PATH)
    for reader in SCORES:
        check_rotation(signals, targets, folds, reader, CHECK / f"B-{reader}")
        print(reader, "complete", flush=True)
