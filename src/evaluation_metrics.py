"""Shared fold metrics for CTG disagreement prediction.

PR-AUC is average precision (AP), not trapezoidal PR-curve area. Both
classes must be present; otherwise AP is undefined (NaN). Spearman is
undefined for constant truth or predictions. A constant score with both
classes present gives AP equal to the positive prevalence. Inputs are
aligned positional arrays; use group_bootstrap for prediction-table matching.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


def _vector(values, name):
    """Validate a nonempty, finite, one-dimensional numeric vector."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite 1-D vector")
    return array


def _pair(y_true, y_pred):
    truth = _vector(y_true, "y_true")
    prediction = _vector(y_pred, "y_pred")
    if truth.size != prediction.size:
        raise ValueError("Truth and predictions must have equal length")
    return truth, prediction


def _binary_pair(y_high, y_score):
    high, score = _pair(y_high, y_score)
    if not np.isin(high, (0, 1)).all():
        raise ValueError("D_high must contain only binary labels 0 and 1")
    return high.astype(np.int8), score


def calculate_mae(y_true, y_pred):
    """Mean absolute error; smaller is better."""
    truth, prediction = _pair(y_true, y_pred)
    return float(np.mean(np.abs(truth - prediction)))


def calculate_rmse(y_true, y_pred):
    """Root mean squared error; smaller is better."""
    truth, prediction = _pair(y_true, y_pred)
    return float(np.sqrt(np.mean((truth - prediction) ** 2)))


def calculate_spearman(y_true, y_pred):
    """Spearman rank correlation with average ranks for ties."""
    truth, prediction = _pair(y_true, y_pred)
    if np.all(truth == truth[0]) or np.all(prediction == prediction[0]):
        return float("nan")
    return float(spearmanr(truth, prediction).statistic)


def calculate_pr_auc(y_high, y_score):
    """Average precision for binary high-disagreement labels and ranking scores."""
    high, score = _binary_pair(y_high, y_score)
    if np.unique(high).size != 2:
        return float("nan")
    return float(average_precision_score(high, score))


def score_predictions(y, high, prediction, *, y_score=None):
    """Match feasibility.score_predictions(y, high, prediction)'s interface.

    Use y_score for a separate ranking score or positive-class probability.
    Otherwise regression predictions serve as ranking scores (Scenario A).
    Never pass hard class predictions as probabilities for a classifier.
    """
    truth, pred = _pair(y, prediction)
    labels, score = _binary_pair(high, pred if y_score is None else y_score)
    if len(labels) != len(truth):
        raise ValueError("Regression and classification vectors must match in length")
    return {
        "mae": calculate_mae(truth, pred),
        "rmse": calculate_rmse(truth, pred),
        "spearman": calculate_spearman(truth, pred),
        "pr_auc_ap": calculate_pr_auc(labels, score),
    }
