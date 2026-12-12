"""Measures used for every model (same customers, periods and measures for all)."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             roc_auc_score, root_mean_squared_error)

from . import config


def top_share_captured(y_true, y_pred, share: float = config.BUDGET_SHARE) -> float:
    """Share of total actual spend that comes from the top `share` of customers ranked by prediction.

    The business view: if the retention budget covers the top 10% of the ranking, how much of
    next-90-day spend do those customers bring? Returns NaN for constant predictions, which
    can't rank anyone.
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if np.all(y_pred == y_pred[0]):
        return np.nan
    n = int(np.ceil(len(y_pred) * share))
    top = np.argsort(-y_pred, kind="stable")[:n]   # highest predictions first
    return y_true[top].sum() / y_true.sum()


def regression_scores(y_true, y_pred) -> dict:
    """MAE and RMSE in £, plus the top-10% spend captured."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "top10_captured": top_share_captured(y_true, y_pred),
    }


def classification_scores(y_true, p_buy) -> dict:
    """ROC AUC and PR AUC (ranking), Brier score (accuracy of the probabilities).

    A rule's score (e.g. minus recency) ranks customers but is not a probability, so Brier is
    only computed when every score lies between 0 and 1.
    """
    p = np.asarray(p_buy, dtype=float)
    is_probability = (p.min() >= 0) and (p.max() <= 1)
    return {
        "ROC_AUC": roc_auc_score(y_true, p),
        "PR_AUC": average_precision_score(y_true, p),
        "Brier": brier_score_loss(y_true, p) if is_probability else np.nan,
    }


def paired_bootstrap(y_true, score_a, score_b, metric=roc_auc_score, n: int = 1000, seed: int = 42) -> dict:
    """Is model A really better than model B on these customers?

    Resamples the customers with replacement `n` times and computes metric(A) - metric(B) on the
    same resample each time (paired). If the middle 95% of differences excludes 0, the difference
    is significant. Assumes one row per customer (independent rows), e.g. a single cut-off.
    """
    y, a, b = np.asarray(y_true), np.asarray(score_a), np.asarray(score_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(metric(y[i], a[i]) - metric(y[i], b[i]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": metric(y, a) - metric(y, b), "ci_low": low, "ci_high": high,
            "significant": not (low <= 0 <= high)}


def budget_cutoff(y_true, p_buy, share: float = config.BUDGET_SHARE) -> dict:
    """Cut-off chosen by the budget: contact the top `share` of customers ranked by P(buy).

    Returns the probability cut-off (lowest P among those contacted), how many are contacted,
    precision (share of contacted who buy) and recall (share of all buyers who are contacted).
    """
    y, p = np.asarray(y_true), np.asarray(p_buy, dtype=float)
    n = int(np.ceil(len(p) * share))
    top = np.argsort(-p, kind="stable")[:n]
    return {"share": share, "contacted": n, "cutoff_P": p[top].min(),
            "precision": y[top].mean(), "recall": y[top].sum() / y.sum()}
