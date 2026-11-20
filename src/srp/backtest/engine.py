"""Daily timing, portfolio costs, and replay.

Concept: docs/learn/07_signals_and_backtesting.md#execution-timing
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from srp.backtest.costs import transaction_costs
from srp.backtest.metrics import compute_performance_metrics
from srp.backtest.signals import prediction_to_position
from srp.config import BacktestConfig
from srp.events.bus import EventEmitter


@dataclass
class BacktestResult:
    """Daily backtest ledger, benchmark comparison, summary metrics, and trade log."""

    daily: pd.DataFrame
    metrics: dict[str, float | int | None]
    trade_log: pd.DataFrame


def _trade_log(positions: pd.Series) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    previous = 0.0
    trade_number = 0
    for timestamp, current in positions.items():
        current_value = float(current)
        if np.isclose(current_value, previous):
            continue
        if not np.isclose(previous, 0.0):
            records.append(
                {
                    "date": timestamp,
                    "trade": trade_number,
                    "action": "close",
                    "side": "long" if previous > 0 else "short",
                    "position_before": previous,
                    "position_after": current_value,
                }
            )
        if not np.isclose(current_value, 0.0):
            trade_number += 1
            records.append(
                {
                    "date": timestamp,
                    "trade": trade_number,
                    "action": "open",
                    "side": "long" if current_value > 0 else "short",
                    "position_before": previous,
                    "position_after": current_value,
                }
            )
        previous = current_value
    return pd.DataFrame(
        records, columns=["date", "trade", "action", "side", "position_before", "position_after"]
    )


def run_backtest(
    predictions: pd.Series,
    realized_returns: pd.Series,
    config: BacktestConfig,
    *,
    probabilities_up: pd.Series | None = None,
    daily_volatility: pd.Series | None = None,
    benchmark_returns: pd.Series | None = None,
    next_open_returns: pd.Series | None = None,
    events: EventEmitter | None = None,
    ticker: str = "asset",
) -> BacktestResult:
    """Apply close-t signals to the matching forward return label and account for costs.

    For close-to-close mode, realized_returns[t] is the return from close t to close t+1,
    so positions are not shifted. In next-open mode, callers supply the realized
    open(t+1)-to-close(t+1) return aligned to the signal date t.
    """
    if not predictions.index.equals(realized_returns.index):
        raise ValueError("predictions and realized_returns must have identical ordered indices")
    if not predictions.index.is_monotonic_increasing or predictions.index.has_duplicates:
        raise ValueError("backtest dates must be unique and increasing")
    if config.timing == "next_open":
        if next_open_returns is None or not next_open_returns.index.equals(predictions.index):
            raise ValueError("next_open mode requires aligned open-to-close returns")
        returns = next_open_returns.astype(float)
    else:
        returns = realized_returns.astype(float)
    if returns.isna().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("backtest returns must be finite")
    positions = prediction_to_position(
        predictions,
        rule=config.signal,
        threshold=config.threshold,
        probabilities_up=probabilities_up,
        daily_volatility=daily_volatility,
        target_annual_volatility=config.target_annual_volatility,
        leverage_cap=config.leverage_cap,
    )
    costs = transaction_costs(positions, config)
    gross = positions * returns
    net = gross - costs["cost_total"]
    equity = (1 + net).cumprod()
    drawdown = equity / equity.cummax() - 1
    benchmark = benchmark_returns if benchmark_returns is not None else realized_returns
    if config.timing == "next_open" and benchmark_returns is None:
        benchmark = next_open_returns
    if not benchmark.index.equals(predictions.index):
        raise ValueError("benchmark returns must align with predictions")
    benchmark_equity = (1 + benchmark.astype(float)).cumprod()
    daily = pd.DataFrame(
        {
            "prediction": predictions.astype(float),
            "realized_return": returns.astype(float),
            "position": positions,
            "turnover": costs["turnover"],
            "exposure": positions.abs(),
            "gross_return": gross,
            "commission": costs["commission"],
            "slippage": costs["slippage"],
            "borrow_cost": costs["borrow"],
            "financing_cost": costs["financing"],
            "cost_total": costs["cost_total"],
            "net_return": net,
            "equity_curve": equity,
            "drawdown": drawdown,
            "benchmark_return": benchmark.astype(float),
            "benchmark_equity": benchmark_equity,
        },
        index=predictions.index,
    )
    metrics = compute_performance_metrics(
        net,
        benchmark_returns=benchmark.astype(float),
        positions=positions,
        turnover=costs["turnover"],
    )
    if events is not None and events.bus.subscriber_count:
        for timestamp, row in daily.iterrows():
            events.emit(
                "backtest_step",
                {
                    "ticker": ticker,
                    "date": timestamp.isoformat(),
                    "position": float(row["position"]),
                    "gross_return": float(row["gross_return"]),
                    "net_return": float(row["net_return"]),
                    "equity": float(row["equity_curve"]),
                    "cost": float(row["cost_total"]),
                },
                stage="backtest",
            )
    return BacktestResult(daily=daily, metrics=metrics, trade_log=_trade_log(positions))


def equal_weight_portfolio(results: dict[str, BacktestResult]) -> BacktestResult:
    """Combine per-ticker ledgers into a daily rebalanced equal-weight portfolio."""
    if not results:
        raise ValueError("at least one ticker result is required")
    net = pd.concat(
        {ticker: result.daily["net_return"] for ticker, result in results.items()}, axis=1
    )
    gross = pd.concat(
        {ticker: result.daily["gross_return"] for ticker, result in results.items()}, axis=1
    )
    benchmark = pd.concat(
        {ticker: result.daily["benchmark_return"] for ticker, result in results.items()}, axis=1
    )
    costs = pd.concat(
        {ticker: result.daily["cost_total"] for ticker, result in results.items()}, axis=1
    )
    turnover = pd.concat(
        {ticker: result.daily["turnover"] for ticker, result in results.items()}, axis=1
    )
    exposure = pd.concat(
        {ticker: result.daily["exposure"] for ticker, result in results.items()}, axis=1
    )
    positions = pd.concat(
        {ticker: result.daily["position"] for ticker, result in results.items()}, axis=1
    )
    portfolio_net = net.mean(axis=1, skipna=True)
    portfolio_gross = gross.mean(axis=1, skipna=True)
    portfolio_benchmark = benchmark.mean(axis=1, skipna=True)
    portfolio_cost = costs.mean(axis=1, skipna=True)
    portfolio_turnover = turnover.mean(axis=1, skipna=True)
    portfolio_exposure = exposure.mean(axis=1, skipna=True)
    portfolio_position = positions.mean(axis=1, skipna=True)
    equity = (1 + portfolio_net).cumprod()
    benchmark_equity = (1 + portfolio_benchmark).cumprod()
    daily = pd.DataFrame(
        {
            "gross_return": portfolio_gross,
            "net_return": portfolio_net,
            "cost_total": portfolio_cost,
            "turnover": portfolio_turnover,
            "exposure": portfolio_exposure,
            "position": portfolio_position,
            "equity_curve": equity,
            "drawdown": equity / equity.cummax() - 1,
            "benchmark_return": portfolio_benchmark,
            "benchmark_equity": benchmark_equity,
        }
    )
    metrics = compute_performance_metrics(
        portfolio_net,
        benchmark_returns=portfolio_benchmark,
        positions=portfolio_exposure,
        turnover=portfolio_turnover,
    )
    return BacktestResult(daily, metrics, pd.DataFrame())
