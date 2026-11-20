"""Adjusted OHLCV retrieval via yfinance. Concept: docs/learn/02_data_layer.md#yfinance"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)
PRICE_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


class DataDownloadError(RuntimeError):
    """Raised when market data remain unavailable after all retry attempts."""


def _column_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Extract one ticker from yfinance's single- or multi-ticker column layout."""
    if raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([], name="Date"))
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        selected: pd.DataFrame | None = None
        for level in range(frame.columns.nlevels):
            values = frame.columns.get_level_values(level).astype(str)
            matches = values.str.upper() == ticker.upper()
            if matches.any():
                selected = frame.loc[:, matches]
                selected.columns = selected.columns.droplevel(level)
                break
        if (
            selected is None
            and frame.columns.nlevels == 2
            and len(set(frame.columns.get_level_values(1))) == 1
        ):
            selected = frame.droplevel(1, axis=1)
        if selected is None:
            return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([], name="Date"))
        frame = selected
    frame.columns = [str(c).strip().title() for c in frame.columns]
    if "Adj Close" in frame.columns and "Close" not in frame.columns:
        frame["Close"] = frame["Adj Close"]
    for column in PRICE_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    frame = frame.loc[:, list(PRICE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize()
    frame.index.name = "Date"
    return frame.sort_index()


def download_prices(
    tickers: Sequence[str],
    start: date | str,
    end: date | str | None = None,
    retries: int = 4,
    backoff_seconds: float = 1.0,
    downloader: Callable[..., Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Download dividend- and split-adjusted daily OHLCV, retrying transient failures."""
    symbols = list(dict.fromkeys(t.upper() for t in tickers))
    if not symbols:
        raise ValueError("at least one ticker is required")
    if retries < 1 or backoff_seconds <= 0:
        raise ValueError("retries and backoff_seconds must be positive")
    if downloader is None:
        import yfinance as yf

        downloader = yf.download
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            raw = downloader(
                tickers=symbols,
                start=str(start),
                end=str(end) if end is not None else None,
                interval="1d",
                auto_adjust=True,
                actions=True,
                group_by="ticker",
                multi_level_index=True,
                threads=False,
                progress=False,
                keepna=False,
                timeout=30,
            )
            if raw is None or not isinstance(raw, pd.DataFrame):
                raise DataDownloadError("yfinance returned no dataframe")
            result = {ticker: _column_frame(raw, ticker) for ticker in symbols}
            missing = [ticker for ticker, frame in result.items() if frame.empty]
            if missing:
                raise DataDownloadError(f"no daily bars returned for: {', '.join(missing)}")
            return result
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                delay = backoff_seconds * (2**attempt)
                logger.warning(
                    "Market data request failed (%s); retrying in %.1f seconds", exc, delay
                )
                time.sleep(delay)
    raise DataDownloadError(
        f"download failed after {retries} attempts: {last_error}"
    ) from last_error
