"""Sharpe inference under skew, kurtosis, short samples, and model selection.

Concept: docs/learn/10_significance.md#sharpe-inference
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _moments(returns: pd.Series | np.ndarray) -> tuple[np.ndarray, float, float, float]:
    values = np.asarray(returns, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 4:
        raise ValueError("Sharpe inference requires at least four finite returns")
    std = float(np.std(values, ddof=1))
    if std == 0:
        raise ValueError("Sharpe inference is undefined for constant returns")
    sharpe = float(np.mean(values) / std)
    centered = values - np.mean(values)
    skew = float(np.mean(centered**3) / np.mean(centered**2) ** 1.5)
    kurtosis = float(np.mean(centered**4) / np.mean(centered**2) ** 2)
    return values, sharpe, skew, kurtosis


def probabilistic_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    benchmark_sharpe: float = 0.0,
) -> float:
    """Probability estimated (per-period) Sharpe exceeds a benchmark Sharpe."""
    values, sharpe, skew, kurtosis = _moments(returns)
    variance_factor = 1 - skew * sharpe + (kurtosis - 1) * sharpe**2 / 4
    if variance_factor <= 0:
        raise ValueError("Sharpe sampling variance is nonpositive for these moments")
    z_score = (sharpe - benchmark_sharpe) * np.sqrt(values.size - 1) / np.sqrt(variance_factor)
    return float(norm.cdf(z_score))


def deflated_sharpe(
    returns: pd.Series | np.ndarray,
    *,
    trials: int = 1,
    trial_sharpe_std: float | None = None,
) -> dict[str, float | int | None]:
    """Return PSR and selection-adjusted DSR using the expected best null Sharpe.

    If actual cross-trial Sharpe dispersion is available, callers should provide
    it. Otherwise a single-trial asymptotic standard error supplies the scale and
    the output flags this assumption through `trial_sharpe_std`.
    """
    values, sharpe, skew, kurtosis = _moments(returns)
    if trials < 1:
        raise ValueError("trials must be at least one")
    variance_factor = 1 - skew * sharpe + (kurtosis - 1) * sharpe**2 / 4
    if variance_factor <= 0:
        raise ValueError("Sharpe sampling variance is nonpositive for these moments")
    standard_error = float(np.sqrt(variance_factor / (values.size - 1)))
    dispersion = trial_sharpe_std if trial_sharpe_std is not None else standard_error
    if dispersion < 0:
        raise ValueError("trial_sharpe_std cannot be negative")
    if trials == 1 or dispersion == 0:
        expected_max = 0.0
    else:
        euler_gamma = 0.5772156649015329
        expected_max = dispersion * (
            (1 - euler_gamma) * norm.ppf(1 - 1 / trials)
            + euler_gamma * norm.ppf(1 - 1 / (trials * np.e))
        )
    psr = probabilistic_sharpe_ratio(values)
    dsr = probabilistic_sharpe_ratio(values, float(expected_max))
    return {
        "observations": int(values.size),
        "per_period_sharpe": sharpe,
        "probabilistic_sharpe_ratio": psr,
        "deflated_sharpe_ratio": dsr,
        "expected_max_null_sharpe": float(expected_max),
        "trial_sharpe_std": float(dispersion),
        "trials": int(trials),
        "used_estimated_trial_dispersion": trial_sharpe_std is None,
    }


def minimum_track_record_length(
    returns: pd.Series | np.ndarray,
    *,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Approximate observations needed for PSR to exceed confidence.

    Sharpe ratios use the same per-period frequency as the supplied returns.
    """
    values, sharpe, skew, kurtosis = _moments(returns)
    del values
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if sharpe <= benchmark_sharpe:
        return float("inf")
    variance_factor = 1 - skew * sharpe + (kurtosis - 1) * sharpe**2 / 4
    if variance_factor <= 0:
        raise ValueError("Sharpe sampling variance is nonpositive for these moments")
    z = norm.ppf(confidence)
    return float(1 + variance_factor * (z / (sharpe - benchmark_sharpe)) ** 2)
