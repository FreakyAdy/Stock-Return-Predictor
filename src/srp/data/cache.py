"""Parquet data cache with verifiable metadata and age checks.

Concept: docs/learn/02_data_layer.md#cache
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd


class ParquetCache:
    """Store each symbol/date-range pair as parquet plus a JSON provenance record."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, ticker: str, start: date | str, end: date | str | None) -> tuple[Path, Path]:
        key = f"{ticker.upper()}|{start}|{end or 'latest'}"
        digest = hashlib.sha256(key.encode()).hexdigest()[:12]
        slug = "".join(c if c.isalnum() else "_" for c in ticker.upper()).strip("_")
        stem = f"{slug}_{digest}"
        return self.root / f"{stem}.parquet", self.root / f"{stem}.json"

    def load(
        self,
        ticker: str,
        start: date | str,
        end: date | str | None = None,
        *,
        refresh: bool = False,
        max_age: timedelta = timedelta(hours=24),
        allow_stale: bool = False,
    ) -> pd.DataFrame | None:
        """Return an intact, matching cache entry or None when missing/stale/forced-refresh."""
        if refresh:
            return None
        data_path, meta_path = self._paths(ticker, start, end)
        if not data_path.is_file() or not meta_path.is_file():
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                metadata["ticker"] != ticker.upper()
                or metadata["start"] != str(start)
                or metadata["end"] != str(end)
            ):
                return None
            written = datetime.fromisoformat(metadata["downloaded_at"])
            stale = datetime.now(UTC) - written.astimezone(UTC) > max_age
            if stale and not allow_stale:
                return None
            frame = pd.read_parquet(data_path)
            actual_digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
            if actual_digest != metadata["sha256"]:
                return None
            if not isinstance(frame.index, pd.DatetimeIndex):
                frame.index = pd.to_datetime(frame.index)
            frame.index.name = "Date"
            return frame
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None

    def save(
        self, ticker: str, frame: pd.DataFrame, start: date | str, end: date | str | None = None
    ) -> Path:
        """Atomically persist parquet and metadata after a successful fetch."""
        data_path, meta_path = self._paths(ticker, start, end)
        temp_path = data_path.with_suffix(".tmp.parquet")
        stored = frame.copy()
        stored.index.name = "Date"
        stored.to_parquet(temp_path, engine="pyarrow", index=True)
        temp_path.replace(data_path)
        try:
            import yfinance

            yfinance_version = yfinance.__version__
        except ImportError:
            yfinance_version = "unavailable"
        metadata = {
            "ticker": ticker.upper(),
            "start": str(start),
            "end": str(end),
            "downloaded_at": datetime.now(UTC).isoformat(),
            "yfinance_version": yfinance_version,
            "rows": len(frame),
            "columns": list(map(str, frame.columns)),
            "first_date": stored.index.min().isoformat() if len(stored) else None,
            "last_date": stored.index.max().isoformat() if len(stored) else None,
            "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        }
        temp_meta = meta_path.with_suffix(".tmp.json")
        temp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temp_meta.replace(meta_path)
        return data_path
