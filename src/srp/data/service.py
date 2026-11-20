"""Cache-first data orchestration. Concept: docs/learn/02_data_layer.md#cache"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from srp.data.cache import ParquetCache
from srp.data.downloader import download_prices
from srp.events.bus import EventEmitter
from srp.events.emitters import stage_events


def load_prices(
    tickers: list[str],
    start: date | str,
    end: date | str | None,
    cache_dir: str | Path,
    *,
    refresh: bool = False,
    retries: int = 4,
    backoff_seconds: float = 1.0,
    events: EventEmitter | None = None,
) -> dict[str, pd.DataFrame]:
    """Use fresh cached bars where possible and fetch/cache only missing symbols."""
    cache = ParquetCache(cache_dir)
    frames: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    with stage_events(
        events, "data", metadata={"tickers": tickers, "start": str(start), "end": str(end)}
    ):
        for ticker in tickers:
            cached = cache.load(ticker, start, end, refresh=refresh)
            if cached is None:
                missing.append(ticker)
            else:
                frames[ticker] = cached
        if missing:
            downloaded = download_prices(
                missing, start, end, retries=retries, backoff_seconds=backoff_seconds
            )
            for ticker, frame in downloaded.items():
                cache.save(ticker, frame, start, end)
                frames[ticker] = frame
        if events is not None and events.bus.subscriber_count:
            for ticker, frame in frames.items():
                events.emit(
                    "ticker_downloaded",
                    {
                        "ticker": ticker,
                        "source": "cache" if ticker not in missing else "yfinance",
                        "rows": len(frame),
                        "first_date": frame.index.min().isoformat() if len(frame) else None,
                        "last_date": frame.index.max().isoformat() if len(frame) else None,
                    },
                    stage="data",
                    critical=True,
                )
    return {ticker: frames[ticker] for ticker in tickers}
