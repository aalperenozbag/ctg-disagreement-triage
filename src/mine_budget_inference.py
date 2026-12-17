"""Stage 8 review-budget inference for fixed, validated outer predictions.

All strategies share source-group multiplicities across folds, repeats and
reader rotations. The test-fold budget is recomputed on replicated rows.
No models are fitted. See mine_budget_handoff for the input/approval gate.
"""
from math import ceil
from numbers import Integral

import numpy as np
import pandas as pd

from .budget_metrics import BUDGETS, budget_to_k, top_k_indices

STRATEGIES = ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'oracle')
METRICS = ('recall_at_k', 'precision_at_k', 'mean_selected_disagreement')
ROTATIONS = ('A', 'B-doctor1', 'B-doctor2', 'B-doctor3')
FOLD = ['repeat', 'outer_fold']
KEYS = FOLD + ['sequence_id', 'source_record_group', 'seed']


def divide(num, den):
    """Undefined denominators remain NaN."""
    num, den = np.broadcast_arrays(num, den)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def _capacities(weights):
    n = weights.sum(axis=1)
    # Empty resampled fold is undefined, not an artificial one-row fold.
    k = np.where(n[:, None] > 0,
                 np.maximum(1, n[:, None] * np.array(BUDGETS) // 100), 0)
    return n, k


def _metrics(hits, selected_truth, positives, k):
    return np.stack([divide(hits, positives), divide(hits, k),
                     divide(selected_truth, k)], axis=-1)


def weighted_rank_metrics(weights, high, truth, order):
    """Top-k on replicated rows without materializing duplicates.

    Multiplicity copies are adjacent in score/ID order. A partial boundary
    group/segment contributes only the number of copies that fit the budget.
    Return [draw, budget, metric], even when a fold is empty or has no positives.
    """
    weights = np.asarray(weights)
    high, truth, order = np.asarray(high), np.asarray(truth), np.asarray(order)
    if (weights.ndim != 2 or weights.shape[1] != len(high) or len(high) == 0
            or not np.issubdtype(weights.dtype, np.integer) or (weights < 0).any()
            or truth.shape != high.shape or high.ndim != 1
            or not np.isin(high, [0, 1]).all() or not np.isfinite(truth).all()
            or (truth < 0).any() or not np.issubdtype(order.dtype, np.integer)
            or not np.array_equal(np.sort(order), np.arange(len(high)))):
        raise ValueError('Invalid weighted ranking inputs')
    _, k = _capacities(weights)
    w = weights[:, order]
    before = np.cumsum(w, axis=1) - w
    positives = (weights * high).sum(axis=1)
    out = []
    for j in range(len(BUDGETS)):
        selected = np.minimum(w, np.maximum(0, k[:, j, None] - before))
        out.append(_metrics((selected * high[order]).sum(axis=1),
                            (selected * truth[order]).sum(axis=1), positives, k[:, j]))
    return np.stack(out, axis=1)


def random_expected_metrics(weights, high, truth):
    """Exact conditional mean of uniform random top-k on replicated rows.

    S0 point metrics use the official 1,000-permutation inclusion frequencies.
    Bootstrap CIs integrate random ordering analytically, to estimate sampling
    uncertainty of expected random review, not extra Monte Carlo noise.
    """
    n, k = _capacities(weights)
    positives = (weights * high).sum(axis=1)
    total_truth = (weights * truth).sum(axis=1)
    inclusion = divide(k, n[:, None])
    return _metrics(inclusion * positives[:, None], inclusion * total_truth[:, None],
                    positives[:, None], k)


def random_point_metrics(part):
    n = len(part)
    k = np.array([budget_to_k(n, b) for b in BUDGETS])
    p = part[[f'S0_p{b}' for b in BUDGETS]].to_numpy(float)
    high, truth = part.D_high.to_numpy(int), part.oracle.to_numpy(float)
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=0), k, rtol=0, atol=1e-8)
            or not np.allclose(p * 1000, np.rint(p * 1000), rtol=0, atol=1e-8)
            or (np.diff(p, axis=1) < -1e-10).any()):
        raise ValueError('Invalid S0 inclusion frequencies or review capacity')
    return _metrics(high @ p, truth @ p, high.sum(), k)


def _validate_blocks(blocks):
    if set(blocks) != set(ROTATIONS):
        raise ValueError('Require A and all three B rotations')
    ordered = {}
    for name in ROTATIONS:
        part = blocks[name]
        required = KEYS + ['D_high', 'oracle', *STRATEGIES[1:-1], *[f'S0_p{b}' for b in BUDGETS]]
        if (part.empty or part.columns.duplicated().any() or not set(required) <= set(part)
                or part[required].isna().any().any()
                or part.duplicated(FOLD + ['sequence_id']).any()
                or part.duplicated(['repeat', 'sequence_id']).any()):
            raise ValueError(f'Invalid input rows: {name}')
        part = part.sort_values(KEYS).reset_index(drop=True)
        ids = part[KEYS].to_numpy(float)
        if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
            raise ValueError('Invalid integer keys')
        if (part.groupby('sequence_id').source_record_group.nunique().gt(1).any()
                or part.groupby(['repeat', 'source_record_group']).outer_fold.nunique().gt(1).any()
                or part.groupby('repeat').sequence_id.nunique().ne(part.sequence_id.nunique()).any()
                or part.groupby('repeat').seed.nunique().gt(1).any()):
            raise ValueError('Invalid group or repeat assignments')
        if (not part.D_high.isin([0, 1]).all() or (part.oracle < 0).any()
                or not np.isfinite(part[list(STRATEGIES[1:])].to_numpy(float)).all()):
            raise ValueError('Invalid labels, truth or scores')
        if name != 'A' and not part[KEYS].equals(ordered['A'][KEYS]):
            raise ValueError('Rotation keys must match A exactly')
        ordered[name] = part
    return ordered


def evaluate(blocks, *, n_boot=2000, seed=42, batch_size=64):
    """Return fold point records, macro point arrays and synchronized draws.

    All rotations must already have passed the handoff audit. Equal fold
    weighting; B-reader-mean averages all three rotations within each draw.
    A missing fold metric propagates NaN rather than changing fold weights.
    """
    if (not isinstance(n_boot, Integral) or n_boot < 2
            or not isinstance(batch_size, Integral) or batch_size < 1):
        raise ValueError('Require at least two draws and positive batch size')
    blocks = _validate_blocks(blocks)
    codes, groups = pd.factorize(blocks['A'].source_record_group, sort=True)
    n = len(groups)
    if n < 2:
        raise ValueError('Need at least two groups')
    rng = np.random.default_rng(seed)
    counts = np.array([np.bincount(rng.integers(n, size=n), minlength=n)
                       for _ in range(n_boot)], dtype=np.int32)
    points, draws, fold_rows = {}, {}, []
    for name, part in blocks.items():
        shape = (len(STRATEGIES), len(BUDGETS), len(METRICS))
        point = np.zeros(shape)
        sample = np.zeros((n_boot, *shape))
        folds = list(part.groupby(FOLD, sort=True))
        for (repeat, fold), g in folds:
            high, truth = g.D_high.to_numpy(int), g.oracle.to_numpy(float)
            one = np.ones((1, len(g)), dtype=np.int32)
            random_expectation = random_expected_metrics(one, high, truth)[0]
            local = [random_point_metrics(g)]
            orders = [top_k_indices(g[s], g.sequence_id, len(g)) for s in STRATEGIES[1:]]
            local.extend(weighted_rank_metrics(one, high, truth, order)[0] for order in orders)
            local = np.array(local)
            point += local
            for j, strategy in enumerate(STRATEGIES):
                for b, percent in enumerate(BUDGETS):
                    k = budget_to_k(len(g), percent)
                    fold_rows.append(dict(rotation=name, repeat=repeat, outer_fold=fold,
                                          strategy=strategy, budget_pct=percent, test_size=len(g),
                                          k=k, positives=int(high.sum()),
                                          **dict(zip(METRICS, local[j, b])),
                                          **{f"random_expected_{m}": random_expectation[b, i]
                                             if strategy == "S0" else np.nan
                                             for i, m in enumerate(METRICS)}))
            for start in range(0, n_boot, batch_size):
                w = counts[start:start+batch_size, codes[g.index]]
                sample[start:start+len(w), 0] += random_expected_metrics(w, high, truth)
                for j, order in enumerate(orders, 1):
                    sample[start:start+len(w), j] += weighted_rank_metrics(w, high, truth, order)
        points[name], draws[name] = point / len(folds), sample / len(folds)
    points['B-reader-mean'] = np.mean([points[r] for r in ROTATIONS[1:]], axis=0)
    draws['B-reader-mean'] = np.mean([draws[r] for r in ROTATIONS[1:]], axis=0)
    return pd.DataFrame(fold_rows), points, draws


def interval(point, samples, min_valid_fraction=.95):
    valid = np.asarray(samples)[np.isfinite(samples)]
    enough = (np.isfinite(point) and len(valid) >= max(2, ceil(len(samples)*min_valid_fraction)))
    lo, hi = np.quantile(valid, [.025, .975]) if enough else (np.nan, np.nan)
    return dict(ci_low=lo, ci_high=hi, n_valid=len(valid), n_boot=len(samples),
                ci_available=bool(enough))


def centered_bootstrap_p(point, samples):
    """Approximate two-sided null-centered bootstrap p-value, +1 correction."""
    stats = interval(point, samples)
    if not stats['ci_available']:
        return np.nan
    valid = np.asarray(samples)[np.isfinite(samples)]
    return (1 + np.count_nonzero(np.abs(valid - point) >= abs(point))) / (len(valid) + 1)


def holm_adjust(pvalues):
    """Holm step-down; missing tests remain in the planned family size."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or np.isinf(p).any() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid p-values')
    known = np.flatnonzero(np.isfinite(p))
    order = known[np.argsort(p[known], kind='stable')]
    out = np.full(len(p), np.nan)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(order)))))
    return out


def summarize(points, draws, fold_metrics):
    """Marginal intervals, paired differences and relative-to-S0 results.

    Holm family: 4 predeclared contrasts x 6 budgets per rotation/metric.
    A and B-reader-mean recall families are primary; all others secondary.
    This choice is explicit and should be agreed before the formal run.
    """
    summary, pairs, gains = [], [], []
    # Keep the official Monte Carlo point and analytic CI estimand distinct.
    # The S0 recall interval can be very narrow because E[recall | fold] = k/N.
    expected_random = {}
    for rotation in ROTATIONS:
        rows = fold_metrics[(fold_metrics.rotation == rotation) & (fold_metrics.strategy == "S0")]
        expected_random[rotation] = (rows.groupby("budget_pct")[[f"random_expected_{m}" for m in METRICS]]
                                     .agg(lambda s: s.mean(skipna=False)).loc[list(BUDGETS)].to_numpy())
    expected_random["B-reader-mean"] = np.mean([expected_random[r] for r in ROTATIONS[1:]], axis=0)
    for rotation, p in points.items():
        d = draws[rotation]
        for b, budget in enumerate(BUDGETS):
            for m, metric in enumerate(METRICS):
                for j, strategy in enumerate(STRATEGIES):
                    v = p[j,b,m]
                    ci_reference = expected_random[rotation][b,m] if strategy == "S0" else v
                    summary.append(dict(rotation=rotation, budget_pct=budget, metric=metric,
                                        strategy=strategy, estimate=v, ci_reference_estimate=ci_reference,
                                        ci_estimand="expected_random_review" if strategy == "S0" else "strategy_metric",
                                        **interval(ci_reference,d[:,j,b,m])))
                for candidate in ('S4','S5'):
                    for baseline in ('S1','S2'):
                        c, a = STRATEGIES.index(candidate), STRATEGIES.index(baseline)
                        diff = p[c,b,m] - p[a,b,m]
                        sample = d[:,c,b,m] - d[:,a,b,m]
                        pairs.append(dict(rotation=rotation, budget_pct=budget, metric=metric,
                                          candidate=candidate, baseline=baseline,
                                          difference=diff, **interval(diff,sample),
                                          p_raw=centered_bootstrap_p(diff,sample),
                                          primary=(metric=='recall_at_k' and rotation in ('A','B-reader-mean'))))
            # The headline gain is the ratio of macro recall values, not the mean of ratios.
            for j, strategy in enumerate(STRATEGIES[1:],1):
                base, cand = p[0,b,0], p[j,b,0]
                ratio = float(divide(cand, base))
                # Same draw multiplicities; S0 draw is its conditional expectation.
                samples = divide(d[:,j,b,0], d[:,0,b,0])
                ci_reference = float(divide(cand, expected_random[rotation][b,0]))
                gains.append(dict(rotation=rotation,budget_pct=budget,strategy=strategy,
                                  recall_ratio=ratio, relative_increase_pct=100*(ratio-1),
                                  ratio_vs_expected_random=ci_reference,
                                  ci_estimand="ratio_vs_expected_random_review",
                                  **interval(ci_reference,samples)))
    pairs = pd.DataFrame(pairs)
    pairs['p_holm'] = pairs.groupby(['rotation','metric'],sort=False).p_raw.transform(holm_adjust)
    pairs['reject_holm_0_05'] = pairs.p_holm.le(.05).where(pairs.p_holm.notna(), pd.NA).astype('boolean')
    pairs['holm_family_size'] = pairs.groupby(['rotation','metric']).p_raw.transform('size')
    return pd.DataFrame(summary), pairs, pd.DataFrame(gains)
