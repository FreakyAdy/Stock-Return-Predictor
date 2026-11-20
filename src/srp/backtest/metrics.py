"""Risk and return metrics from net daily returns.

Concept: docs/learn/08_performance_metrics.md#cagr-and-annualized-returns
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _max_drawdown_duration(drawdown: pd.Series) -> int:
    below_peak = drawdown < 0
    groups = (~below_peak).cumsum()
    lengths = below_peak.groupby(groups).sum()
    return int(lengths.max()) if len(lengths) else 0


def compute_performance_metrics(
    returns: pd.Series,
    *,
    benchmark_returns: pd.Series | None = None,
    positions: pd.Series | None = None,
    turnover: pd.Series | None = None,
    annualization: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float | int | None]:
    """Compute standard performance and risk metrics from an already net-of-cost series."""
    if annualization < 1 or risk_free_rate < 0:
        raise ValueError("annualization must be positive and risk_free_rate nonnegative")
    values = pd.to_numeric(returns, errors="coerce").dropna().astype(float)
    if values.empty:
        raise ValueError("at least one finite return is required")
    if (values <= -1).any():
        raise ValueError("returns at or below -100% make the equity curve nonpositive")
    equity = (1 + values).cumprod()
    years = len(values) / annualization
    cagr = float(equity.iloc[-1] ** (1 / years) - 1)
    annual_return = float(values.mean() * annualization)
    annual_volatility = (
        float(values.std(ddof=1) * np.sqrt(annualization)) if len(values) > 1 else 0.0
    )
    excess = values - risk_free_rate / annualization
    daily_std = float(excess.std(ddof=1)) if len(values) > 1 else 0.0
    sharpe = float(excess.mean() / daily_std * np.sqrt(annualization)) if daily_std > 0 else None
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_deviation = float(np.sqrt(np.mean(downside**2)))
    sortino = (
        float(excess.mean() / downside_deviation * np.sqrt(annualization))
        if downside_deviation > 0
        else None
    )
    drawdown = equity / equity.cummax() - 1
    max_drawdown = float(drawdown.min())
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown < 0 else None
    wins = values[values > 0]
    losses = values[values < 0]
    gross_wins = float(wins.sum())
    gross_losses = float(abs(losses.sum()))
    q05 = float(values.quantile(0.05))
    q95 = float(values.quantile(0.95))
    tail_ratio = abs(q95 / q05) if q05 != 0 else None
    result: dict[str, float | int | None] = {
        "observations": int(len(values)),
        "total_return": float(equity.iloc[-1] - 1),
        "cagr": cagr,
        "annualized_return": annual_return,
        "annualized_volatility": annual_volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "max_drawdown_duration": _max_drawdown_duration(drawdown),
        "hit_rate": float((values > 0).mean()),
        "profit_factor": gross_wins / gross_losses if gross_losses > 0 else None,
        "average_win": float(wins.mean()) if len(wins) else None,
        "average_loss": float(losses.mean()) if len(losses) else None,
        "skew": float(values.skew()) if len(values) > 2 else None,
        "excess_kurtosis": float(values.kurt()) if len(values) > 3 else None,
        "tail_ratio_95_5": tail_ratio,
        "var_95": -q05,
        "cvar_95": -float(values[values <= q05].mean()),
        "turnover": float(turnover.reindex(values.index).sum()) if turnover is not None else None,
        "average_exposure": float(positions.reindex(values.index).abs().mean())
        if positions is not None
        else None,
        "beta_vs_benchmark": None,
        "alpha_annualized_vs_benchmark": None,
    }
    if benchmark_returns is not None:
        aligned = pd.concat(
            [values.rename("strategy"), benchmark_returns.rename("benchmark")], axis=1
        ).dropna()
        if len(aligned) > 1 and aligned["benchmark"].var(ddof=1) > 0:
            beta = aligned["strategy"].cov(aligned["benchmark"]) / aligned["benchmark"].var(ddof=1)
            alpha_daily = aligned["strategy"].mean() - beta * aligned["benchmark"].mean()
            result["beta_vs_benchmark"] = float(beta)
            result["alpha_annualized_vs_benchmark"] = float(alpha_daily * annualization)
    return result
