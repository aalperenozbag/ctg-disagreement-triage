"""Deterministic top-k metrics for the held-out review-budget experiment.

Use one scenario/reader/repeat/outer fold at a time. Percent budgets use
floor(n * percent / 100), with a minimum of one record. Ties are broken by
ascending sequence_id, never by the true label or disagreement.
"""
from numbers import Integral

import numpy as np
import pandas as pd

if __package__:
    from .evaluation_metrics import _binary_pair, _vector
else:
    from evaluation_metrics import _binary_pair, _vector

BUDGETS = (5, 10, 15, 20, 30, 50)


def budget_to_k(n, percent):
    """Convert an agreed integer percentage to a segment count."""
    if (not isinstance(n, Integral) or isinstance(n, bool) or n < 1
            or not isinstance(percent, Integral) or isinstance(percent, bool)
            or not 1 <= percent <= 100):
        raise ValueError('Require a positive segment count and integer percent in 1..100')
    return max(1, n * percent // 100)


def top_k_indices(y_score, sequence_ids, k):
    """Select highest scores, with ascending segment ID as a stable tie-break."""
    scores = _vector(y_score, 'y_score')
    ids = _vector(sequence_ids, 'sequence_id')
    if len(ids) != len(scores) or len(np.unique(ids)) != len(ids) or not np.all(ids == np.floor(ids)):
        raise ValueError('Require one unique integer sequence_id per score')
    if not isinstance(k, Integral) or isinstance(k, bool) or not 1 <= k <= len(scores):
        raise ValueError('k must be an integer in 1..N')
    return np.lexsort((ids, -scores))[:k]


def at_k(y_high, y_score, sequence_ids, k, disagreement=None):
    """Return recall, precision and optionally mean true disagreement at k.

    No positives: recall is undefined (NaN), precision is zero. Ranking
    depends only on scores and IDs. Disagreement is used for evaluation only.
    """
    high, score = _binary_pair(y_high, y_score)
    chosen = top_k_indices(score, sequence_ids, k)
    hits, positives = int(high[chosen].sum()), int(high.sum())
    result = dict(k=int(k), hits=hits, positives=positives,
                  recall_at_k=hits / positives if positives else float('nan'),
                  precision_at_k=hits / k)
    if disagreement is not None:
        truth = _vector(disagreement, 'disagreement')
        if len(truth) != len(high) or np.any(truth < 0):
            raise ValueError('Require aligned, nonnegative true disagreement')
        result['mean_selected_disagreement'] = float(truth[chosen].mean())
    return result


def recall_at_k(y_high, y_score, sequence_ids, k):
    return at_k(y_high, y_score, sequence_ids, k)['recall_at_k']


def precision_at_k(y_high, y_score, sequence_ids, k):
    return at_k(y_high, y_score, sequence_ids, k)['precision_at_k']


def budget_curve(y_high, y_score, sequence_ids, disagreement=None, budgets=BUDGETS):
    """Metrics for the agreed budgets on a single outer test fold."""
    return pd.DataFrame([dict(budget_pct=b, **at_k(y_high, y_score, sequence_ids,
                         budget_to_k(len(y_high), b), disagreement)) for b in budgets])
