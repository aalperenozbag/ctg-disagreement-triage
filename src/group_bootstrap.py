"""Paired source-record-group bootstrap for fixed outer-test predictions.

One comparison at a time (one scenario, reader and target). Sample the
unique source groups with replacement, using the same multiplicities for
both models and every repeat/fold. All segments of a selected group travel
together. Recompute metrics within each outer fold; average folds equally,
matching feasibility.py's model_summary.csv. No re-training is performed;
intervals are conditional on the saved cross-validation predictions.

Return (summary, draws) for baseline, candidate and candidate-baseline.
For MAE/RMSE a negative difference favors the candidate; for AP/Spearman a
positive one does. Undefined folds/draws remain NaN, never zero. Percentile
intervals require >=95% valid paired draws by default (and at least two).
"""

from math import ceil

import numpy as np
import pandas as pd

if __package__:
    from .evaluation_metrics import _pair, _binary_pair, calculate_spearman
else:
    from evaluation_metrics import _pair, _binary_pair, calculate_spearman


KEYS = ["scenario", "reader", "target", "repeat", "outer_fold", "sequence_id"]
GROUP = "source_record_group"
REQUIRED = KEYS + [GROUP, "model", "y_true", "D_high", "y_pred", "y_score"]
METRICS = ("mae", "rmse", "spearman", "pr_auc_ap")


def _prepare(table):
    missing = set(REQUIRED) - set(table.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if table.empty or table.columns.duplicated().any():
        raise ValueError("Prediction table must be nonempty with unique columns")
    columns = REQUIRED + (["seed"] if "seed" in table else [])
    frame = table[columns].copy()
    # Scenario A reader is deliberately blank (read_csv typically gives NaN).
    frame["reader"] = frame["reader"].fillna("").astype(str).str.strip()
    if frame.isna().any().any():
        raise ValueError("Missing prediction keys, labels or scores")
    if any(frame[name].nunique() != 1 for name in ("scenario", "reader", "target", "model")):
        raise ValueError("Use one scenario, reader, target and model per table")
    scenario, reader = frame.iloc[0][["scenario", "reader"]]
    if scenario not in ("A", "B") or (scenario == "A" and reader) or (scenario == "B" and not reader):
        raise ValueError("Scenario A requires an empty reader; B requires a reader")
    if frame.duplicated(KEYS).any() or frame.duplicated(["repeat", "sequence_id"]).any():
        raise ValueError("Duplicate outer-test prediction for a segment/repeat")
    if frame.groupby("sequence_id")[GROUP].nunique().gt(1).any():
        raise ValueError("Source group changes across repeats")
    if frame.groupby(["repeat", GROUP])["outer_fold"].nunique().gt(1).any():
        raise ValueError("Source group occurs in multiple test folds within a repeat")
    if "seed" in frame and frame.groupby("repeat")["seed"].nunique().gt(1).any():
        raise ValueError("Multiple seeds within one repeat")
    # Every repeat must cover the same segments once.
    if frame.groupby("repeat")["sequence_id"].nunique().ne(frame["sequence_id"].nunique()).any():
        raise ValueError("Repeats must cover the same segment IDs")
    frame["y_true"], frame["y_pred"] = _pair(frame["y_true"], frame["y_pred"])
    frame["D_high"], frame["y_score"] = _binary_pair(frame["D_high"], frame["y_score"])
    return frame


def align_predictions(baseline, candidate):
    """Match outer test predictions exactly; never silently drop unmatched rows.

    The tables must each contain a single model. Return a matched table with
    shared keys, group, truth and labels, plus model-specific prediction and
    ranking-score columns (suffixes _baseline and _candidate).
    """
    left, right = _prepare(baseline), _prepare(candidate)
    if ("seed" in left) != ("seed" in right):
        raise ValueError("Seed column must be present in both tables or neither")
    matched = left.merge(right, on=KEYS, how="outer", validate="one_to_one",
                         suffixes=("_baseline", "_candidate"), indicator=True)
    if not matched["_merge"].eq("both").all():
        raise ValueError("Prediction keys do not match exactly")
    for name in [GROUP, "D_high"] + (["seed"] if "seed" in left else []):
        if not matched[f"{name}_baseline"].eq(matched[f"{name}_candidate"]).all():
            raise ValueError(f"Mismatched {name} for paired predictions")
    if not np.allclose(matched["y_true_baseline"], matched["y_true_candidate"], rtol=0, atol=1e-10):
        raise ValueError("Mismatched y_true for paired predictions")
    for name in [GROUP, "D_high", "y_true"] + (["seed"] if "seed" in left else []):
        matched[name] = matched[f"{name}_baseline"]
    return matched.drop(columns=["_merge"]).sort_values(KEYS).reset_index(drop=True)


def _weighted_mean(weights, values):
    total = weights.sum(axis=1)
    return np.divide(weights @ values, total, out=np.full(len(weights), np.nan), where=total > 0)


def _weighted_ap(weights, labels, scores):
    """AP on replicated rows, using multiplicities and grouping tied scores.

    Equivalent to sklearn average_precision_score on the resampled rows;
    score ties must be accumulated before computing precision increments.
    """
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
    ordered_weights = weights[:, order]
    tp = np.add.reduceat(ordered_weights * labels[order], starts, axis=1)
    selected = np.add.reduceat(ordered_weights, starts, axis=1)
    cum_tp, cum_selected = np.cumsum(tp, axis=1), np.cumsum(selected, axis=1)
    precision = np.divide(cum_tp, cum_selected, out=np.zeros_like(cum_tp, dtype=float),
                          where=cum_selected > 0)
    positive, total = cum_tp[:, -1], cum_selected[:, -1]
    return np.divide((precision * tp).sum(axis=1), positive,
                     out=np.full(len(weights), np.nan), where=(positive > 0) & (positive < total))


def _fold_scores(weights, fold, suffix, metrics):
    truth = fold["y_true"].to_numpy(float)
    pred = fold[f"y_pred_{suffix}"].to_numpy(float)
    high = fold["D_high"].to_numpy(int)
    score = fold[f"y_score_{suffix}"].to_numpy(float)
    result = {}
    if "mae" in metrics:
        result["mae"] = _weighted_mean(weights, np.abs(truth - pred))
    if "rmse" in metrics:
        result["rmse"] = np.sqrt(_weighted_mean(weights, (truth - pred) ** 2))
    if "pr_auc_ap" in metrics:
        result["pr_auc_ap"] = _weighted_ap(weights, high, score)
    if "spearman" in metrics:
        # Spearman ranks must be recomputed after resampling, including ties.
        result["spearman"] = np.array([
            calculate_spearman(np.repeat(truth, w), np.repeat(pred, w)) if w.sum() else np.nan
            for w in weights
        ])
    return np.column_stack([result[name] for name in metrics])


def paired_group_bootstrap(baseline, candidate, *, n_boot=2000, seed=42,
                           confidence=0.95, metrics=("mae", "pr_auc_ap"),
                           min_valid_fraction=0.95, batch_size=32):
    """Estimate paired group-bootstrap percentile CIs for mean outer-fold metrics.

    Inputs are separate model prediction DataFrames, matching the shared
    CSV schema. Use default metrics for K2/M1 feasibility; RMSE and Spearman
    are also supported. Do not pool repeats or treat segments as independent.
    A draw with an undefined fold metric is invalid for that metric's paired
    comparison. CIs are not emitted if too few valid draws remain.
    """
    metrics = tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics) or not set(metrics) <= set(METRICS):
        raise ValueError("Select distinct supported metrics")
    if (not isinstance(n_boot, (int, np.integer)) or n_boot < 2 or
            not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError("n_boot must be >=2 and batch_size >=1")
    if not 0 < confidence < 1 or not 0 < min_valid_fraction <= 1:
        raise ValueError("Invalid confidence or valid-draw fraction")
    matched = align_predictions(baseline, candidate)
    group_codes, groups = pd.factorize(matched[GROUP], sort=True)
    n_groups = len(groups)
    if n_groups < 2:
        raise ValueError("At least two source groups are required")
    partitions = [(fold, group_codes[fold.index])
                  for _, fold in matched.groupby(["repeat", "outer_fold"], sort=True)]
    n_folds = len(partitions)
    suffixes = ("baseline", "candidate")

    def evaluate(multiplicities):
        # Summing deliberately propagates NaN: never average different fold sets.
        sums = np.zeros((len(multiplicities), 2, len(metrics)))
        for fold, codes in partitions:
            weights = multiplicities[:, codes]
            for index, suffix in enumerate(suffixes):
                sums[:, index, :] += _fold_scores(weights, fold, suffix, metrics)
        return sums / n_folds

    observed = evaluate(np.ones((1, n_groups), dtype=np.int64))[0]
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, 2, len(metrics)))
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        # Same sampled group counts for both models and all outer folds/repeats.
        counts = np.array([np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
                           for _ in range(size)])
        samples[start:start + size] = evaluate(counts)

    alpha = (1 - confidence) / 2
    rows, draw_columns = [], {"draw": np.arange(1, n_boot + 1)}
    for index, name in enumerate(metrics):
        base, cand = samples[:, 0, index], samples[:, 1, index]
        valid = np.isfinite(base) & np.isfinite(cand)
        diff = np.where(valid, cand - base, np.nan)
        n_valid = int(valid.sum())
        ok = n_valid >= max(2, ceil(n_boot * min_valid_fraction)) and np.isfinite(observed[:, index]).all()
        def interval(values):
            return np.quantile(values[valid], [alpha, 1 - alpha]) if ok else (np.nan, np.nan)
        b_lo, b_hi = interval(base)
        c_lo, c_hi = interval(cand)
        d_lo, d_hi = interval(diff)
        rows.append(dict(metric=name, baseline_model=str(baseline["model"].iloc[0]),
                         candidate_model=str(candidate["model"].iloc[0]),
                         baseline=observed[0, index], candidate=observed[1, index],
                         difference=observed[1, index] - observed[0, index],
                         baseline_ci_low=b_lo, baseline_ci_high=b_hi,
                         candidate_ci_low=c_lo, candidate_ci_high=c_hi,
                         difference_ci_low=d_lo, difference_ci_high=d_hi,
                         n_groups=n_groups, n_outer_folds=n_folds, n_paired_rows=len(matched),
                         n_boot=n_boot, n_valid=n_valid, confidence=confidence, seed=seed,
                         min_valid_fraction=min_valid_fraction, ci_available=bool(ok)))
        draw_columns[f"{name}_baseline"] = base
        draw_columns[f"{name}_candidate"] = cand
        draw_columns[f"{name}_difference"] = diff
    return pd.DataFrame(rows), pd.DataFrame(draw_columns)
