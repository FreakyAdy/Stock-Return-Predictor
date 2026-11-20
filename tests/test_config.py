"""Configuration contract tests."""

from pathlib import Path

import pytest

from srp.config import AppConfig, load_config


def test_default_config_loads() -> None:
    config = load_config(Path("configs/default.yaml"))
    assert config.data.benchmark == "SPY"
    assert config.monte_carlo.n_resamples >= 10_000


def test_unknown_keys_fail() -> None:
    with pytest.raises(ValueError):
        AppConfig.model_validate({"modle": {"name": "random_forest"}})


def test_benchmark_must_be_in_universe() -> None:
    with pytest.raises(ValueError):
        AppConfig.model_validate({"data": {"tickers": ["AAPL"], "benchmark": "SPY"}})
