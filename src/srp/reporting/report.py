"""Evidence-centered Markdown and HTML research report rendering."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_markdown_report(
    summary: dict[str, Any],
    *,
    model_metrics: dict[str, Any],
    bootstrap_intervals: pd.DataFrame | None = None,
    validation_rows: pd.DataFrame | None = None,
    significance: dict[str, Any] | None = None,
    permutation_results: dict[str, Any] | None = None,
    sensitivity_rows: pd.DataFrame | None = None,
) -> str:
    """Render core performance, prediction, uncertainty, and limitations evidence."""
    lines = [
        f"# Research run: {summary['run_id']}",
        "",
        f"- Data: {summary.get('first_date', 'n/a')} to {summary.get('last_date', 'n/a')}",
        f"- Assets: {', '.join(summary.get('tickers', []))}",
        f"- Model: {summary.get('model', 'n/a')}",
        f"- OOS observations: {summary.get('observations', 'n/a')}",
        "",
        "## Portfolio performance",
        "",
        "| Metric | Value |\n|---|---:|",
    ]
    for metric in (
        "total_return",
        "cagr",
        "annualized_volatility",
        "sharpe",
        "sortino",
        "max_drawdown",
        "hit_rate",
        "turnover",
        "beta_vs_benchmark",
        "alpha_annualized_vs_benchmark",
    ):
        lines.append(f"| {metric.replace('_', ' ')} | {_fmt(model_metrics.get(metric))} |")
    if bootstrap_intervals is not None:
        lines.extend(
            [
                "",
                "## Stationary bootstrap percentile intervals",
                "",
                "| Metric | 2.5% | Median | 97.5% |",
                "|---|---:|---:|---:|",
            ]
        )
        for metric, row in bootstrap_intervals.iterrows():
            lines.append(
                f"| {metric.replace('_', ' ')} | {_fmt(row['lower'])} | "
                f"{_fmt(row['median'])} | {_fmt(row['upper'])} |"
            )
    if validation_rows is not None and not validation_rows.empty:
        lines.extend(["", "## Forecast quality by asset", ""])
        columns = list(validation_rows.columns)
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join(["---"] * len(columns)) + "|")
        for _, row in validation_rows.iterrows():
            lines.append("| " + " | ".join(_fmt(row[column]) for column in columns) + " |")
    if significance is not None:
        lines.extend(["", "## Sharpe inference", "", "| Statistic | Value |", "|---|---:|"])
        for key, value in significance.items():
            lines.append(f"| {key.replace('_', ' ')} | {_fmt(value)} |")
    if permutation_results:
        lines.extend(
            [
                "",
                "## Circular-shift tests",
                "",
                "| Asset | Observed Sharpe | p-value |",
                "|---|---:|---:|",
            ]
        )
        for ticker, result in sorted(permutation_results.items()):
            lines.append(
                f"| {ticker} | {_fmt(result.get('observed_sharpe'))} | "
                f"{_fmt(result.get('p_value'))} |"
            )
    if sensitivity_rows is not None and not sensitivity_rows.empty:
        keep = [
            name
            for name in (
                "refit_frequency",
                "total_cost_bps",
                "threshold",
                "cagr",
                "sharpe",
                "max_drawdown",
            )
            if name in sensitivity_rows.columns
        ]
        lines.extend(
            [
                "",
                "## Sensitivity grid (first 12 configured cells; full data in "
                "`monte_carlo/sensitivity.csv`)",
                "",
                "| " + " | ".join(keep) + " |",
                "|" + "|".join(["---"] * len(keep)) + "|",
            ]
        )
        for _, row in sensitivity_rows.loc[:, keep].head(12).iterrows():
            lines.append("| " + " | ".join(_fmt(row[name]) for name in keep) + " |")
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "These are historical, out-of-sample simulation results for the saved configuration. "
            "They do not establish that the return process is stationary or that the strategy will "
            "remain profitable. Yahoo Finance data may be revised, the universe is not "
            "survivorship-free, modeled costs are assumptions, and model or threshold selection "
            "can still overfit. Review the saved data-quality report, event stream, prediction "
            "ledger, and trial count before interpreting any metric.",
            "",
            "Artifacts and provenance are stored beside this report. The bootstrap fan is a "
            "resampling diagnostic, not a forecast interval for future prices.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_report(markdown: str, output_dir: str | Path) -> tuple[Path, Path]:
    """Write Markdown and a minimal escaped HTML rendition."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    md_path = directory / "report.md"
    html_path = directory / "report.html"
    md_path.write_text(markdown, encoding="utf-8")
    html_body = "<br>\n".join(html.escape(line) for line in markdown.splitlines())
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Research report</title>"
        "<style>body{font:16px system-ui;max-width:1000px;margin:3rem auto;"
        "padding:0 1rem;line-height:1.6}</style>"
        f"<main>{html_body}</main>",
        encoding="utf-8",
    )
    return md_path, html_path


def write_metrics_json(metrics: dict[str, Any], path: str | Path) -> Path:
    """Persist JSON-compatible metrics with nonfinite values normalized to null."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metrics, indent=2, allow_nan=False, default=_fmt), encoding="utf-8"
    )
    return destination
