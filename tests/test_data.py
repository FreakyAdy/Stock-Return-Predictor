"""Tests for data normalization, cache integrity, and validation findings."""

import json
from datetime import timedelta

import pandas as pd
import pytest

from srp.data.cache import ParquetCache
from srp.data.downloader import DataDownloadError, _column_frame, download_prices
from srp.data.universe import load_universe
from srp.data.validation import validate_data


def _bars(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [100.0] * len(index),
            "High": [101.0] * len(index),
            "Low": [99.0] * len(index),
            "Close": [100.0] * len(index),
            "Volume": [1000] * len(index),
        },
        index=index,
    )


def test_flattens_both_yfinance_multiindex_orders() -> None:
    index = pd.date_range("2024-01-02", periods=2, freq="B")
    for columns in [
        pd.MultiIndex.from_product([["AAPL", "MSFT"], ["Open", "High", "Low", "Close", "Volume"]]),
        pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["AAPL", "MSFT"]]),
    ]:
        raw = pd.DataFrame(1.0, index=index, columns=columns)
        frame = _column_frame(raw, "AAPL")
        assert list(frame.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert len(frame) == 2


def test_downloader_uses_explicit_adjustment_and_retries_empty() -> None:
    index = pd.date_range("2024-01-02", periods=2, freq="B")
    calls: list[dict[str, object]] = []

    def fetch(**kwargs: object) -> pd.DataFrame:
        calls.append(kwargs)
        if len(calls) == 1:
            return pd.DataFrame()
        columns = pd.MultiIndex.from_product([["AAPL"], ["Open", "High", "Low", "Close", "Volume"]])
        return pd.DataFrame(
            [[100, 101, 99, 100, 10], [101, 102, 100, 101, 12]], index=index, columns=columns
        )

    result = download_prices(
        ["aapl"], "2024-01-01", retries=2, backoff_seconds=0.001, downloader=fetch
    )
    assert len(calls) == 2
    assert calls[-1]["auto_adjust"] is True
    assert calls[-1]["multi_level_index"] is True
    assert result["AAPL"].loc[index[1], "Close"] == 101


def test_downloader_raises_after_retries() -> None:
    with pytest.raises(DataDownloadError):
        download_prices(["AAPL"], "2024-01-01", retries=1, downloader=lambda **_: pd.DataFrame())


def test_cache_round_trip_and_digest_check(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    frame = _bars(pd.date_range("2024-01-02", periods=2, freq="B"))
    path = cache.save("AAPL", frame, "2024-01-01")
    loaded = cache.load("AAPL", "2024-01-01")
    expected = frame.copy()
    expected.index.name = "Date"
    pd.testing.assert_frame_equal(loaded, expected, check_freq=False)
    assert cache.load("AAPL", "2024-01-01", refresh=True) is None
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["sha256"] = "invalid"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert cache.load("AAPL", "2024-01-01", allow_stale=True) is None


def test_cache_staleness_is_enforced(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    cache.save("AAPL", _bars(pd.date_range("2024-01-02", periods=2, freq="B")), "2024-01-01")
    assert cache.load("AAPL", "2024-01-01", max_age=timedelta(seconds=0)) is None


def test_validation_flags_outlier_and_can_drop_invalid_price() -> None:
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    frame = _bars(index)
    frame.loc[index[1], "Close"] = 200
    frame.loc[index[2], "Close"] = 0
    cleaned, report = validate_data({"AAPL": frame}, min_history=2, policy="drop")
    codes = {issue.code for issue in report.issues}
    assert "absurd_return" in codes
    assert "nonpositive_price" in codes
    assert len(cleaned["AAPL"]) == 2
    assert report.dropped_rows["AAPL"] == 1


def test_validation_removes_empty_holiday_bars_even_under_warn_policy() -> None:
    index = pd.DatetimeIndex(["2026-05-22", "2026-05-25", "2026-05-26"])
    frame = _bars(index)
    frame.loc[index[1], :] = float("nan")

    cleaned, report = validate_data({"SPY": frame}, min_history=2, policy="warn")

    assert cleaned["SPY"].index.equals(index[[0, 2]])
    assert report.dropped_rows["SPY"] == 1
    assert [issue.code for issue in report.issues] == ["empty_ohlcv_bar"]


def test_validation_fail_policy_raises_for_short_history() -> None:
    with pytest.raises(ValueError, match="insufficient_history"):
        validate_data(
            {"AAPL": _bars(pd.date_range("2024-01-02", periods=2, freq="B"))},
            min_history=10,
            policy="fail",
        )


def test_universe_loader_deduplicates_and_normalizes() -> None:
    assert load_universe(["aapl", "MSFT", "AAPL"]) == ["AAPL", "MSFT"]
