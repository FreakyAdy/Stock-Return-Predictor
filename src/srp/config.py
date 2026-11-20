"""Typed, validated application configuration.

Concept: docs/learn/11_engineering_practices.md#configuration-driven-runs
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Reject unknown keys so misspelled research settings cannot pass silently."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ValidationPolicy(StrEnum):
    """Response to data quality findings."""

    FAIL = "fail"
    WARN = "warn"
    DROP = "drop"


class DataConfig(StrictModel):
    tickers: list[str] = Field(
        default_factory=lambda: ["SPY", "QQQ", "AAPL", "MSFT", "JPM", "XOM", "^VIX"]
    )
    benchmark: str = "SPY"
    vix_ticker: str = "^VIX"
    start_date: date = date(2012, 1, 1)
    end_date: date | None = None
    cache_dir: Path = Path("data/cache")
    refresh: bool = False
    retries: int = Field(default=4, ge=1, le=10)
    retry_backoff_seconds: float = Field(default=1.0, gt=0)
    validation_policy: ValidationPolicy = ValidationPolicy.WARN
    absurd_return_threshold: float = Field(default=0.40, gt=0)
    min_history: int = Field(default=1500, ge=300)

    @model_validator(mode="after")
    def validate_dates_and_tickers(self) -> DataConfig:
        if self.end_date is not None and self.start_date >= self.end_date:
            raise ValueError("start_date must precede end_date")
        object.__setattr__(self, "tickers", list(dict.fromkeys(t.upper() for t in self.tickers)))
        object.__setattr__(self, "benchmark", self.benchmark.upper())
        object.__setattr__(self, "vix_ticker", self.vix_ticker.upper())
        if not self.tickers:
            raise ValueError("at least one ticker is required")
        if self.benchmark not in self.tickers:
            raise ValueError("benchmark must be included in tickers")
        return self


class FeatureConfig(StrictModel):
    return_lags: int = Field(default=20, ge=1, le=100)
    dead_zone: float = Field(default=0.0, ge=0)
    warmup: int = Field(default=200, ge=60)


class ValidationConfig(StrictModel):
    mode: str = Field(default="expanding", pattern="^(expanding|rolling)$")
    initial_train_size: int = Field(default=1260, ge=100)
    test_size: int = Field(default=21, ge=1)
    refit_frequency: int = Field(default=21, ge=1)
    embargo: int = Field(default=1, ge=0)
    rolling_window: int | None = Field(default=None, ge=100)
    inner_splits: int = Field(default=3, ge=2)
    tune: bool = False

    @model_validator(mode="after")
    def require_rolling_window(self) -> ValidationConfig:
        if self.mode == "rolling" and self.rolling_window is None:
            raise ValueError("rolling_window is required in rolling mode")
        if self.mode == "rolling" and int(self.rolling_window or 0) < self.initial_train_size:
            raise ValueError("rolling_window must be at least initial_train_size")
        return self


class ModelConfig(StrictModel):
    name: str = Field(
        default="random_forest",
        pattern="^(zero|mean|momentum|ridge|logistic|random_forest|lstm|lightgbm)$",
    )
    task: str = Field(default="regression", pattern="^(regression|classification)$")
    random_seed: int = 42
    n_estimators: int = Field(default=150, ge=10, le=2000)
    max_depth: int | None = Field(default=6, ge=1, le=100)
    min_samples_leaf: int = Field(default=20, ge=1)
    max_features: str | float = "sqrt"
    lstm_window: int = Field(default=20, ge=2)
    lstm_hidden_size: int = Field(default=32, ge=4)
    lstm_layers: int = Field(default=1, ge=1, le=4)
    lstm_dropout: float = Field(default=0.1, ge=0, lt=1)
    lstm_epochs: int = Field(default=30, ge=1)
    lstm_learning_rate: float = Field(default=0.001, gt=0)
    lstm_weight_decay: float = Field(default=0.0001, ge=0)
    lstm_batch_size: int = Field(default=64, ge=1)

    @field_validator("max_features")
    @classmethod
    def validate_max_features(cls, value: str | float) -> str | float:
        if isinstance(value, str) and value not in {"sqrt", "log2"}:
            raise ValueError("max_features must be sqrt, log2, or a fraction in (0, 1]")
        if isinstance(value, float) and not 0 < value <= 1:
            raise ValueError("numeric max_features must be in (0, 1]")
        return value

    @model_validator(mode="after")
    def validate_model_task(self) -> ModelConfig:
        if self.name == "logistic" and self.task != "classification":
            raise ValueError("logistic model requires classification task")
        if self.name == "ridge" and self.task != "regression":
            raise ValueError("ridge model requires regression task")
        return self


class BacktestConfig(StrictModel):
    signal: str = Field(
        default="sign", pattern="^(sign|threshold|probability|volatility_target|long_only)$"
    )
    threshold: float = Field(default=0.0, ge=0)
    timing: str = Field(default="close_to_close", pattern="^(close_to_close|next_open)$")
    commission_bps: float = Field(default=2.0, ge=0)
    slippage_bps: float = Field(default=1.0, ge=0)
    borrow_annual_rate: float = Field(default=0.03, ge=0)
    financing_annual_rate: float = Field(default=0.0, ge=0)
    target_annual_volatility: float = Field(default=0.10, gt=0)
    leverage_cap: float = Field(default=1.0, gt=0)


class MonteCarloConfig(StrictModel):
    n_resamples: int = Field(default=10_000, ge=100)
    seed: int = 2026
    block_length: int | None = Field(default=None, ge=1)
    sensitivity_costs_bps: list[float] = Field(default_factory=lambda: [0.0, 1.0, 5.0, 10.0, 20.0])
    sensitivity_thresholds: list[float] = Field(default_factory=lambda: [0.0, 0.001, 0.002, 0.005])
    sensitivity_refit_frequencies: list[int] = Field(default_factory=lambda: [1, 5, 21])
    permutation_resamples: int = Field(default=1000, ge=100)


class AppConfig(StrictModel):
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    monte_carlo: MonteCarloConfig = Field(default_factory=MonteCarloConfig)
    output_dir: Path = Path("runs")
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR)$")


def load_config(path: str | Path) -> AppConfig:
    """Load and validate YAML configuration from a file."""
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a YAML mapping")
    return AppConfig.model_validate(raw)
