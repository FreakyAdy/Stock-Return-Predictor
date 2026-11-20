"""Robustness grid over trading costs, thresholds, and refit schedules.

Concept: docs/learn/10_significance.md#sensitivity-analysis
"""

from __future__ import annotations

import threading

import pandas as pd

from srp.backtest.engine import run_backtest
from srp.config import BacktestConfig
from srp.events.bus import EventEmitter


def sensitivity_grid(
    predictions_by_refit_frequency: dict[int, pd.Series],
    realized_returns: pd.Series,
    benchmark_returns: pd.Series,
    base_config: BacktestConfig,
    *,
    costs_bps: list[float],
    thresholds: list[float],
    events: EventEmitter | None = None,
    cancel_event: threading.Event | None = None,
) -> pd.DataFrame:
    """Re-evaluate fixed OOS forecasts under trading-cost and signal choices.

    Each refit-frequency prediction series must come from a separately executed
    chronological validation run. The function does not infer alternative refit
    forecasts from one existing series.
    """
    if not predictions_by_refit_frequency:
        raise ValueError("at least one refit-frequency prediction series is required")
    if any(cost < 0 for cost in costs_bps) or any(threshold < 0 for threshold in thresholds):
        raise ValueError("costs and thresholds must be nonnegative")
    records: list[dict[str, float | int | None]] = []
    total = len(predictions_by_refit_frequency) * len(costs_bps) * len(thresholds)
    completed = 0
    for frequency, forecast in sorted(predictions_by_refit_frequency.items()):
        if frequency < 1:
            raise ValueError("refit frequencies must be positive")
        common = forecast.index.intersection(realized_returns.index).intersection(
            benchmark_returns.index
        )
        if len(common) < 4:
            raise ValueError(f"refit frequency {frequency} has fewer than four aligned forecasts")
        for cost in costs_bps:
            for threshold in thresholds:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("run cancellation requested between sensitivity cells")
                config = base_config.model_copy(
                    update={
                        "commission_bps": cost / 2,
                        "slippage_bps": cost / 2,
                        "threshold": threshold,
                        "signal": "threshold" if threshold > 0 else base_config.signal,
                    }
                )
                result = run_backtest(
                    forecast.reindex(common),
                    realized_returns.reindex(common),
                    config,
                    benchmark_returns=benchmark_returns.reindex(common),
                )
                record: dict[str, float | int | None] = {
                    "refit_frequency": int(frequency),
                    "total_cost_bps": float(cost),
                    "threshold": float(threshold),
                    **result.metrics,
                }
                records.append(record)
                completed += 1
                if events is not None:
                    events.emit(
                        "sensitivity_cell",
                        {"completed": completed, "total": total, **record},
                        stage="monte_carlo",
                    )
    return pd.DataFrame.from_records(records).sort_values(
        ["refit_frequency", "total_cost_bps", "threshold"], ignore_index=True
    )
