"""Out-of-sample predictive skill statistics.

Concept: docs/learn/08_performance_metrics.md#directional-accuracy-and-binomial-test
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import log_loss, roc_auc_score


def classification_metrics(
    actual_labels: pd.Series | np.ndarray,
    probabilities_up: pd.Series | np.ndarray,
) -> dict[str, float | int | None]:
    """Evaluate OOS up probabilities against binary future-return labels."""
    actual = np.asarray(actual_labels, dtype=float).reshape(-1)
    probability = np.asarray(probabilities_up, dtype=float).reshape(-1)
    valid = np.isfinite(actual) & np.isfinite(probability)
    actual = actual[valid].astype(int)
    probability = np.clip(probability[valid], 1e-12, 1 - 1e-12)
    if not len(actual) or not np.isin(actual, [0, 1]).all():
        raise ValueError("classification metrics require finite binary labels")
    prediction = (probability > 0.5).astype(int)
    unique = np.unique(actual)
    balanced: float | None = None
    auc: float | None = None
    if len(unique) == 2:
        sensitivity = float(np.mean(prediction[actual == 1] == 1))
        specificity = float(np.mean(prediction[actual == 0] == 0))
        balanced = (sensitivity + specificity) / 2
        auc = float(roc_auc_score(actual, probability))
    return {
        "n": int(len(actual)),
        "classification_accuracy": float(np.mean(prediction == actual)),
        "balanced_accuracy": balanced,
        "brier_score": float(np.mean((probability - actual) ** 2)),
        "log_loss": float(log_loss(actual, probability, labels=[0, 1])),
        "roc_auc": auc,
        "positive_rate": float(np.mean(actual)),
    }


def prediction_metrics(
    actual_returns: pd.Series | np.ndarray,
    predictions: pd.Series | np.ndarray,
    benchmark_predictions: pd.Series | np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """Compute prediction quality strictly on the supplied OOS observations."""
    actual = np.asarray(actual_returns, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]
    if not len(actual):
        raise ValueError("prediction metrics require at least one finite observation")
    correlation = (
        spearmanr(predicted, actual).statistic
        if len(actual) > 1 and np.unique(predicted).size > 1 and np.unique(actual).size > 1
        else np.nan
    )
    directional_hits = int(np.sum(np.sign(predicted) == np.sign(actual)))
    directional_accuracy = directional_hits / len(actual)
    directional_p = float(
        binomtest(directional_hits, len(actual), 0.5, alternative="greater").pvalue
    )
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    zero_rmse = float(np.sqrt(np.mean(actual**2)))
    result: dict[str, float | int | None] = {
        "n": int(len(actual)),
        "ic_spearman": float(correlation) if np.isfinite(correlation) else None,
        "rmse": rmse,
        "zero_baseline_rmse": zero_rmse,
        "directional_accuracy": directional_accuracy,
        "directional_binomial_p": directional_p,
        "r2_oos_ct": None,
    }
    if benchmark_predictions is not None:
        benchmark = np.asarray(benchmark_predictions, dtype=float)[valid]
        denominator = float(np.sum((actual - benchmark) ** 2))
        if denominator > 0:
            result["r2_oos_ct"] = float(1 - np.sum((actual - predicted) ** 2) / denominator)
    return result
