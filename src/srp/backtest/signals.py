"""Prediction-to-position rules.

Concept: docs/learn/07_signals_and_backtesting.md#signal-to-position
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def prediction_to_position(
    predictions: pd.Series,
    *,
    rule: str = "sign",
    threshold: float = 0.0,
    probabilities_up: pd.Series | None = None,
    daily_volatility: pd.Series | None = None,
    target_annual_volatility: float = 0.10,
    leverage_cap: float = 1.0,
    annualization: int = 252,
) -> pd.Series:
    """Map a dated forecast into bounded positions using only same-date information."""
    if threshold < 0 or leverage_cap <= 0 or target_annual_volatility <= 0 or annualization <= 0:
        raise ValueError("threshold must be nonnegative; sizing limits must be positive")
    forecast = pd.to_numeric(predictions, errors="coerce")
    if rule == "sign":
        position = np.sign(forecast)
    elif rule == "threshold":
        position = pd.Series(
            np.select([forecast > threshold, forecast < -threshold], [1.0, -1.0], default=0.0),
            index=forecast.index,
        )
    elif rule == "long_only":
        position = (forecast > threshold).astype(float)
    elif rule == "probability":
        if probabilities_up is None or not probabilities_up.index.equals(forecast.index):
            raise ValueError("probability rule requires aligned probabilities_up")
        if ((probabilities_up.dropna() < 0) | (probabilities_up.dropna() > 1)).any():
            raise ValueError("up probabilities must lie in [0, 1]")
        position = 2 * probabilities_up - 1
    elif rule == "volatility_target":
        if daily_volatility is None or not daily_volatility.index.equals(forecast.index):
            raise ValueError("volatility targeting requires aligned trailing volatility")
        safe_vol = pd.to_numeric(daily_volatility, errors="coerce").clip(lower=1e-8)
        scale = (target_annual_volatility / (safe_vol * np.sqrt(annualization))).clip(
            upper=leverage_cap
        )
        position = np.sign(forecast) * scale
    else:
        raise ValueError(f"unknown signal rule: {rule}")
    return (
        pd.Series(position, index=forecast.index, dtype=float)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
