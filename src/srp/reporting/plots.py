"""Interactive, portable HTML figures produced from saved run artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


def save_equity_plot(daily: pd.DataFrame, path: str | Path, title: str = "Strategy equity") -> Path:
    """Write a self-contained HTML equity curve with benchmark and drawdown."""
    figure = go.Figure()
    if "equity_curve" in daily:
        figure.add_trace(go.Scatter(x=daily.index, y=daily.equity_curve, name="Strategy"))
    if "benchmark_equity" in daily:
        figure.add_trace(go.Scatter(x=daily.index, y=daily.benchmark_equity, name="Benchmark"))
    figure.update_layout(
        title=title, xaxis_title="Date", yaxis_title="Growth of $1", template="plotly_white"
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(destination, include_plotlyjs=True, full_html=True)
    return destination


def save_fan_plot(fan: pd.DataFrame, observed_equity: pd.Series, path: str | Path) -> Path:
    """Write a stationary-bootstrap wealth fan around the observed strategy path."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=fan.index,
            y=fan.p95,
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=fan.index,
            y=fan.p05,
            fill="tonexty",
            name="5–95% bootstrap fan",
            line={"width": 0},
            opacity=0.22,
        )
    )
    figure.add_trace(
        go.Scatter(x=fan.index, y=fan.p50, name="Bootstrap median", line={"dash": "dot"})
    )
    figure.add_trace(go.Scatter(x=observed_equity.index, y=observed_equity, name="Observed"))
    figure.update_layout(
        title="Stationary bootstrap wealth fan",
        xaxis_title="Date",
        yaxis_title="Growth of $1",
        template="plotly_white",
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(destination, include_plotlyjs=True, full_html=True)
    return destination
