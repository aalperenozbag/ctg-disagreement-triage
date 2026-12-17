"""Verify outer predictions and summarize Table 2 with grouped intervals."""
import numpy as np
import pandas as pd

from .budget_metrics import BUDGETS, budget_to_k
from .evaluation_metrics import score_predictions, calculate_pr_auc
from .group_bootstrap import METRICS, _weighted_ap
from .split_data import KEYS
from .stage7_xgb import FOLD, MEMBERS, s1_score

MATCH = [*FOLD, *KEYS, "seed"]


def reference(folds, targets, reader):
    """Reconstruct test keys and labels solely from the shared partitions."""
    target = f"D_B_{reader}" if reader else "D_SD"
    y = targets.set_index("sequence_id")[target]
    train = folds[folds.outer_role == "train"].copy()
    train["truth"] = train.sequence_id.map(y)
    cuts = train.groupby(FOLD).truth.quantile(.8).rename("cutoff")
    out = folds.loc[folds.outer_role == "test", MATCH].join(cuts, on=FOLD)
    if "doctoravg" in targets:
        train["doctoravg"] = train.sequence_id.map(targets.set_index("sequence_id").doctoravg)
        if not np.isfinite(train.doctoravg).all():
            raise ValueError("Missing or nonfinite training doctoravg")
        centers = train.groupby(FOLD).doctoravg.median().rename("s1_center")
        out = out.join(centers, on=FOLD)
    out["y_true"] = out.sequence_id.map(y)
    out["D_high"] = (out.y_true >= out.cutoff).astype(int)
    return out.sort_values(MATCH).reset_index(drop=True)


def validate(p, expected, reader):
    if p.empty or p.model.nunique() != 1 or p.duplicated(["repeat", "sequence_id"]).any():
        raise ValueError("Expected one model and one prediction per segment per repeat")
    if set(p.reader.fillna("")) != {reader} or set(p.scenario) != {"B" if reader else "A"}:
        raise ValueError("Wrong rotation")
    p = p.sort_values(MATCH).reset_index(drop=True)
    if not p[MATCH].equals(expected[MATCH]):
        raise ValueError("Incomplete or mismatched outer predictions")
    logistic = p.model.iloc[0] == "Logistic"
    target = "D_high" if logistic else (f"D_B_{reader}" if reader else "D_SD")
    if set(p.target) != {target}:
        raise ValueError("Wrong target")
    np.testing.assert_array_equal(p.D_high, expected.D_high)
    np.testing.assert_allclose(p.y_true, expected.D_high if logistic else expected.y_true, atol=1e-10)
    if not np.isfinite(p[["y_pred", "y_score"]]).all().all():
        raise ValueError("Nonfinite predictions")
    if logistic:
        if not p.probability.between(0, 1).all():
            raise ValueError("Invalid probability")
        np.testing.assert_allclose(p.y_score, p.probability)
    if p.model.iloc[0] == "XGBoost":
        if not np.isfinite(p[MEMBERS + ["S1", "S2", "S3", "S4"]]).all().all():
            raise ValueError("Nonfinite strategy input")
        np.testing.assert_allclose(p.predicted_doctoravg, p[MEMBERS].mean(axis=1))
        np.testing.assert_allclose(p.S1, s1_score(p.predicted_doctoravg, expected.s1_center),
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(p.S2, p[MEMBERS].var(axis=1), atol=1e-10)
        np.testing.assert_allclose(p.S4, p.y_pred)
        if not p.S3.between(0, 100).all():
            raise ValueError("Invalid signal loss")
    return p


def centered_ranks(values, weights):
    """Average ranks after replication, centered on (total weight + 1)/2."""
    _, inverse = np.unique(values, return_inverse=True)
    order = np.argsort(inverse)
    starts = np.r_[0, np.flatnonzero(np.diff(inverse[order])) + 1]
    counts = np.add.reduceat(weights[:, order], starts, axis=1)
    ranks = counts.cumsum(axis=1) - (counts + counts.sum(axis=1, keepdims=True)) / 2
    return ranks[:, inverse]


def resampled_metrics(p, w, logistic=False):
    ap = _weighted_ap(w, p.D_high.to_numpy(), p.y_score.to_numpy())
    result = np.full((len(w), 4), np.nan)
    result[:, 3] = ap
    if not logistic:
        y, pred = p.y_true.to_numpy(), p.y_pred.to_numpy()
        err = y - pred
        a, b = centered_ranks(y, w), centered_ranks(pred, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            result[:, 0] = (w * abs(err)).sum(1) / w.sum(1)
            result[:, 1] = np.sqrt((w * err**2).sum(1) / w.sum(1))
            result[:, 2] = (w*a*b).sum(1) / np.sqrt((w*a*a).sum(1) * (w*b*b).sum(1))
    return result


def summarize(p, draws=2000):
    """Return fold scores and draw means. Reuse seed and sorted groups across models."""
    p = p.reset_index(drop=True)
    logistic = p.model.iloc[0] == "Logistic"
    codes, groups = pd.factorize(p.source_record_group, sort=True)
    rng = np.random.default_rng(42)
    n = len(groups)
    counts = np.array([np.bincount(rng.integers(n, size=n), minlength=n)
                       for _ in range(draws)], dtype=np.int32)
    records = []
    boot = np.zeros((draws, 4))
    for (repeat, fold), part in p.groupby(FOLD):
        if logistic:
            scores = dict(mae=np.nan, rmse=np.nan, spearman=np.nan,
                          pr_auc_ap=calculate_pr_auc(part.D_high, part.probability))
        else:
            scores = score_predictions(part.y_true, part.D_high, part.y_pred, y_score=part.y_score)
        records.append(dict(repeat=repeat, outer_fold=fold, **scores))
        for i in range(0, draws, 128):
            w = counts[i:i+128, codes[part.index]]
            boot[i:i+128] += resampled_metrics(part, w, logistic)
    return pd.DataFrame(records), boot / len(records)


def intervals(scores, boot):
    row = {}
    for j, name in enumerate(METRICS):
        x = scores[name]
        valid = np.isfinite(boot[:, j])
        ci = (np.nan, np.nan)
        if valid.mean() >= .95 and x.notna().all():
            ci = np.quantile(boot[valid, j], [.025, .975])
        row.update({name + "_mean": x.mean(skipna=False), name + "_sd": x.std(skipna=False),
                    name + "_low": ci[0], name + "_high": ci[1], name + "_valid": valid.sum()})
    return row


def random_selection(n, seed, draws=1000):
    """Average selection indicators, preserving expected recall and precision."""
    rng = np.random.default_rng(seed)
    k = np.array([budget_to_k(n, percent) for percent in BUDGETS])
    hits = np.zeros((n, len(k)), dtype=int)
    for _ in range(draws):
        hits += rng.permutation(n)[:, None] < k
    return hits / draws


def budget_inputs(p, raters, targets, reader):
    out = p[MATCH + ["scenario", "reader", "target", "D_high", "S1", "S2", "S3", "S4"]].copy()
    out["oracle"] = p.y_true
    for (repeat, fold), part in p.groupby(FOLD):
        probs = random_selection(len(part), [42, repeat, fold])
        for j, b in enumerate(BUDGETS):
            out.loc[part.index, f"S0_p{b}"] = probs[:, j]
    if raters is not None:
        if not raters[MATCH].equals(p[MATCH]):
            raise ValueError("Rater predictions must match test rows")
        names = ["predicted_doctor" + str(i) for i in range(1, 4) if f"doctor{i}" != reader]
        vals = raters[names]
        if not np.isfinite(vals).all().all():
            raise ValueError("Missing rater prediction")
        if reader:
            first = p.sequence_id.map(targets.set_index("sequence_id")[reader])
            out["S5"] = vals.sub(first, axis=0).abs().mean(axis=1)
        else:
            out["S5"] = vals.std(axis=1, ddof=1)
        if "S5" in raters:
            np.testing.assert_allclose(out.S5, raters.S5, atol=1e-9)
    for strategy in ("S1", "S2", "S3", "S4", "S5", "oracle"):
        if strategy in out:
            ranked = out.sort_values([strategy, "sequence_id"], ascending=[False, True])
            out[strategy + "_rank"] = ranked.groupby(FOLD).cumcount() + 1
    return out
