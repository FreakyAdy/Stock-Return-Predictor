"""Explicit OHLCV quality findings and policy. Concept: docs/learn/02_data_layer.md#validation"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Literal

import pandas as pd
import pandas_market_calendars as mcal


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class DataIssue:
    """One finding associated with a symbol and optional observation date."""

    ticker: str
    code: str
    severity: Severity
    message: str
    date: str | None = None


@dataclass
class ValidationReport:
    """Serializable quality report; extreme returns are review flags, not deletions."""

    issues: list[DataIssue] = field(default_factory=list)
    rows: dict[str, int] = field(default_factory=dict)
    dropped_rows: dict[str, int] = field(default_factory=dict)

    @property
    def has_errors(self) -> bool:
        return any(issue.severity is Severity.ERROR for issue in self.issues)

    def to_dict(self) -> dict[str, object]:
        return {
            "issues": [asdict(issue) for issue in self.issues],
            "rows": self.rows,
            "dropped_rows": self.dropped_rows,
            "has_errors": self.has_errors,
        }


def _calendar_sessions(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    calendar_name = "NSE" if ticker.upper().endswith(".NS") else "NYSE"
    try:
        schedule = mcal.get_calendar(calendar_name).schedule(
            start_date=start.date(), end_date=end.date()
        )
        return pd.DatetimeIndex(schedule.index).tz_localize(None).normalize()
    except (KeyError, ValueError):
        return pd.bdate_range(start.normalize(), end.normalize())


def validate_data(
    data: dict[str, pd.DataFrame],
    *,
    min_history: int = 300,
    absurd_return_threshold: float = 0.40,
    zero_volume_streak: int = 5,
    policy: Literal["fail", "warn", "drop"] = "warn",
) -> tuple[dict[str, pd.DataFrame], ValidationReport]:
    """Check OHLCV integrity and optionally drop only structurally invalid observations."""
    if min_history < 1 or absurd_return_threshold <= 0 or zero_volume_streak < 1:
        raise ValueError("validation thresholds must be positive")
    if policy not in {"fail", "warn", "drop"}:
        raise ValueError(f"unknown validation policy: {policy}")
    report = ValidationReport()
    cleaned: dict[str, pd.DataFrame] = {}
    required = {"Open", "High", "Low", "Close", "Volume"}
    for ticker, source in data.items():
        frame = source.copy()
        report.rows[ticker] = len(frame)
        if not isinstance(frame.index, pd.DatetimeIndex):
            frame.index = pd.to_datetime(frame.index)
        if frame.index.tz is not None:
            frame.index = frame.index.tz_localize(None)
        if not frame.index.is_monotonic_increasing:
            report.issues.append(
                DataIssue(ticker, "non_monotonic", Severity.WARNING, "Dates are not sorted")
            )
        if frame.index.has_duplicates:
            duplicate_count = int(frame.index.duplicated(keep="last").sum())
            report.issues.append(
                DataIssue(
                    ticker,
                    "duplicate_dates",
                    Severity.WARNING,
                    f"{duplicate_count} duplicate dates",
                )
            )
            if policy == "drop":
                frame = frame.loc[~frame.index.duplicated(keep="last")]
        frame = frame.sort_index()
        missing_columns = required.difference(frame.columns)
        if missing_columns:
            report.issues.append(
                DataIssue(
                    ticker,
                    "missing_columns",
                    Severity.ERROR,
                    f"Missing columns: {sorted(missing_columns)}",
                )
            )
            cleaned[ticker] = frame
            continue
        empty_bars = frame[list(required)].isna().all(axis=1)
        if empty_bars.any():
            for timestamp in frame.index[empty_bars]:
                report.issues.append(
                    DataIssue(
                        ticker,
                        "empty_ohlcv_bar",
                        Severity.WARNING,
                        "All OHLCV fields are missing; empty bar row removed",
                        timestamp.date().isoformat(),
                    )
                )
            report.dropped_rows[ticker] = int(empty_bars.sum())
            frame = frame.loc[~empty_bars]
        incomplete_bars = frame[list(required)].isna().any(axis=1)
        if incomplete_bars.any():
            severity = Severity.ERROR if policy == "fail" else Severity.WARNING
            for timestamp in frame.index[incomplete_bars]:
                report.issues.append(
                    DataIssue(
                        ticker,
                        "incomplete_ohlcv_bar",
                        severity,
                        "One or more OHLCV fields are missing",
                        timestamp.date().isoformat(),
                    )
                )
            if policy == "drop":
                report.dropped_rows[ticker] = report.dropped_rows.get(ticker, 0) + int(
                    incomplete_bars.sum()
                )
                frame = frame.loc[~incomplete_bars]
        invalid = (frame[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        for timestamp in frame.index[invalid]:
            report.issues.append(
                DataIssue(
                    ticker,
                    "nonpositive_price",
                    Severity.ERROR,
                    "Nonpositive OHLC price",
                    timestamp.date().isoformat(),
                )
            )
        if policy == "drop" and invalid.any():
            report.dropped_rows[ticker] = report.dropped_rows.get(ticker, 0) + int(invalid.sum())
            frame = frame.loc[~invalid]
        if len(frame):
            sessions = _calendar_sessions(ticker, frame.index.min(), frame.index.max())
            missing = sessions.difference(frame.index.normalize())
            if len(missing):
                report.issues.append(
                    DataIssue(
                        ticker,
                        "missing_sessions",
                        Severity.WARNING,
                        f"{len(missing)} missing exchange sessions",
                    )
                )
            returns = frame["Close"].pct_change(fill_method=None)
            outliers = returns.abs() > absurd_return_threshold
            for timestamp in frame.index[outliers.fillna(False)]:
                report.issues.append(
                    DataIssue(
                        ticker,
                        "absurd_return",
                        Severity.WARNING,
                        (
                            f"Absolute daily return exceeds {absurd_return_threshold:.1%}; "
                            "review source data"
                        ),
                        timestamp.date().isoformat(),
                    )
                )
            if not ticker.startswith("^") and "Volume" in frame:
                zeros = frame["Volume"].fillna(0).eq(0)
                runs = zeros.groupby((~zeros).cumsum()).sum()
                if (runs >= zero_volume_streak).any():
                    report.issues.append(
                        DataIssue(
                            ticker,
                            "zero_volume_streak",
                            Severity.WARNING,
                            f"At least {zero_volume_streak} consecutive zero-volume sessions",
                        )
                    )
        if len(frame) < min_history:
            report.issues.append(
                DataIssue(
                    ticker,
                    "insufficient_history",
                    Severity.ERROR,
                    f"{len(frame)} rows; {min_history} required",
                )
            )
        cleaned[ticker] = frame
    if report.has_errors and policy == "fail":
        details = "; ".join(
            f"{i.ticker}:{i.code}" for i in report.issues if i.severity is Severity.ERROR
        )
        raise ValueError(f"data validation failed: {details}")
    return cleaned, report
