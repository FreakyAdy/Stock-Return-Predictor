"""Numerical and chronology tests for feature families and target alignment."""

import numpy as np
import pandas as pd
import pytest

from srp.config import FeatureConfig
from srp.features.engineering import assemble_features, engineer_features
from srp.features.pipeline import split_features_target, validate_feature_columns
from srp.features.targets import build_targets


def _prices(n: int = 320, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2022-01-03", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    open_price = close * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_price, close) * 1.005
    low = np.minimum(open_price, close) * 0.995
    volume = rng.integers(100_000, 1_000_000, n)
    return pd.DataFrame(
        {"Open": open_price, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def test_targets_are_next_close_log_return_and_dead_zone() -> None:
    prices = pd.DataFrame({"Close": [100.0, 110.0, 109.0]})
    targets = build_targets(prices, dead_zone=0.02)
    assert targets.loc[0, "target_return"] == pytest.approx(np.log(1.1))
    assert targets.loc[0, "target_class"] == 1
    assert np.isnan(targets.loc[1, "target_class"])
    assert np.isnan(targets.loc[2, "target_return"])


def test_next_open_target_matches_open_to_close_execution() -> None:
    prices = pd.DataFrame({"Open": [99.0, 102.0, 103.0], "Close": [100.0, 110.0, 109.0]})
    targets = build_targets(prices, timing="next_open")
    assert targets.loc[0, "target_return"] == pytest.approx(np.log(110 / 102))
    assert targets.loc[1, "target_return"] == pytest.approx(np.log(109 / 103))


def test_feature_families_are_present_and_no_raw_close() -> None:
    prices = _prices()
    features = engineer_features(prices, "AAPL", benchmark_prices=prices, vix_prices=prices)
    expected_prefixes = [
        "ret_lag_",
        "price_sma_",
        "price_ema_",
        "sma_cross_",
        "vol_",
        "range_",
        "mom_",
        "rsi_",
        "macd_",
        "bollinger_",
        "price_z_",
        "rolling_skew_",
        "volume_",
        "obv_",
        "dollar_volume_",
        "spy_",
        "beta_",
        "corr_",
        "vix_",
        "dow_",
        "month_",
        "turn_of_month",
    ]
    names = list(features.columns)
    assert all(any(name.startswith(prefix) for name in names) for prefix in expected_prefixes)
    assert "Close" not in names
    assert "target_return" in names and "target_class" in names


def test_no_lookahead_all_feature_families() -> None:
    prices = _prices(340)
    benchmark = _prices(340, 9)
    vix = _prices(340, 11)
    asof = prices.index[300]
    original = engineer_features(prices, "AAPL", benchmark_prices=benchmark, vix_prices=vix)
    changed_prices = prices.copy()
    changed_benchmark = benchmark.copy()
    changed_vix = vix.copy()
    changed_prices.loc[changed_prices.index > asof, ["Open", "High", "Low", "Close", "Volume"]] *= 4
    changed_benchmark.loc[
        changed_benchmark.index > asof, ["Open", "High", "Low", "Close", "Volume"]
    ] *= 3
    changed_vix.loc[changed_vix.index > asof, ["Open", "High", "Low", "Close", "Volume"]] *= 2
    perturbed = engineer_features(
        changed_prices, "AAPL", benchmark_prices=changed_benchmark, vix_prices=changed_vix
    )
    groups = {
        "returns": [c for c in original if c.startswith("ret_lag_")],
        "moving_averages": [
            c for c in original if c.startswith(("price_sma_", "price_ema_", "sma_cross_"))
        ],
        "volatility": [c for c in original if c.startswith(("vol_", "range_"))],
        "momentum": [
            c
            for c in original
            if c.startswith(("mom_", "rsi_", "macd_", "bollinger_", "price_z_", "rolling_"))
        ],
        "volume": [c for c in original if c.startswith(("volume_", "obv_", "dollar_volume_"))],
        "market": [c for c in original if c.startswith(("spy_", "vix_", "beta_", "corr_"))],
        "calendar": [c for c in original if c.startswith(("dow_", "month_", "turn_of_month"))],
    }
    assert all(columns for columns in groups.values())
    for family, columns in groups.items():
        pd.testing.assert_series_equal(
            original.loc[asof, columns], perturbed.loc[asof, columns], check_names=False, obj=family
        )


def test_target_leakage_detector_catches_shifted_future_target() -> None:
    with pytest.raises(ValueError, match="target leakage"):
        validate_feature_columns(["ret_lag_1", "shifted_future_target"])


def test_pipeline_excludes_targets_and_drops_warmup_rows() -> None:
    prices = _prices(320)
    data = {"SPY": prices, "AAPL": _prices(320, 4), "^VIX": _prices(320, 8)}
    frames = assemble_features(data, FeatureConfig(return_lags=3, warmup=60))
    x, y = split_features_target(frames["AAPL"])
    assert "target_return" not in x.columns and "target_class" not in x.columns
    assert x.index.equals(y.index)
    assert len(x) > 0


def test_features_reject_nonpositive_prices() -> None:
    prices = _prices(10)
    prices.iloc[2, prices.columns.get_loc("Close")] = -1
    with pytest.raises(ValueError, match="positive"):
        build_targets(prices)
