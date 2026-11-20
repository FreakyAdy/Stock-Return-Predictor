"""Expanding/rolling OOS evaluation with a purge gap.

Concept: docs/learn/06_walk_forward_validation.md#expanding-and-rolling-windows
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from srp.config import ModelConfig, ValidationConfig
from srp.events.bus import EventEmitter
from srp.models.base import permutation_importance
from srp.models.factory import make_model
from srp.validation.metrics import classification_metrics, prediction_metrics
from srp.validation.tuning import tune_random_forest


@dataclass(frozen=True)
class WalkForwardFold:
    """Integer row positions for one chronological train/test fold."""

    number: int
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass
class WalkForwardResult:
    """Concatenated OOS predictions and fold-level diagnostics."""

    predictions: pd.DataFrame
    fold_metrics: list[dict[str, Any]]
    feature_importance: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    permutation_importance: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    model_fits: int = 0
    configurations_tried: int = 1


def iter_walk_forward_folds(
    n_samples: int,
    *,
    initial_train_size: int,
    test_size: int,
    refit_frequency: int,
    embargo: int = 1,
    mode: str = "expanding",
    rolling_window: int | None = None,
) -> list[WalkForwardFold]:
    """Yield expanding or rolling folds with a strict gap before every test segment."""
    if (
        n_samples < 1
        or initial_train_size < 1
        or test_size < 1
        or refit_frequency < 1
        or embargo < 0
    ):
        raise ValueError(
            "sample sizes and refit frequency must be positive; embargo must be nonnegative"
        )
    if mode not in {"expanding", "rolling"}:
        raise ValueError("mode must be expanding or rolling")
    if mode == "rolling" and (rolling_window is None or rolling_window < 1):
        raise ValueError("rolling mode requires a positive rolling_window")
    block_size = min(test_size, refit_frequency)
    folds: list[WalkForwardFold] = []
    test_start = initial_train_size + embargo
    while test_start < n_samples:
        train_end = test_start - embargo
        train_start = 0 if mode == "expanding" else max(0, train_end - int(rolling_window or 0))
        test_end = min(test_start + block_size, n_samples)
        train_indices = np.arange(train_start, train_end, dtype=int)
        test_indices = np.arange(test_start, test_end, dtype=int)
        if len(train_indices) < initial_train_size and mode == "expanding":
            raise RuntimeError(
                "expanding fold unexpectedly shorter than the initial training window"
            )
        if len(train_indices) == 0:
            raise ValueError("walk-forward fold has no training observations")
        folds.append(WalkForwardFold(len(folds) + 1, train_indices, test_indices))
        test_start = test_end
    if not folds:
        raise ValueError("not enough samples for the configured initial train size and embargo")
    return folds


def _classification_probability(
    model: Any, x: pd.DataFrame, context: pd.DataFrame | None
) -> np.ndarray:
    probabilities = model.predict_proba(x, context)
    classes = np.asarray(model.classes_)
    up_index = np.flatnonzero(classes == 1)
    if not len(up_index):
        raise ValueError("classification model has no positive/up class")
    return probabilities[:, int(up_index[0])]


def walk_forward_predict(
    x: pd.DataFrame,
    y: pd.Series,
    realized_returns: pd.Series,
    model_config: ModelConfig,
    validation_config: ValidationConfig,
    *,
    ticker: str = "asset",
    events: EventEmitter | None = None,
    cancel_event: threading.Event | None = None,
) -> WalkForwardResult:
    """Fit on past rows and generate the sole allowed out-of-sample prediction series."""
    if not x.index.equals(y.index) or not x.index.equals(realized_returns.index):
        raise ValueError("X, y, and realized_returns must have identical ordered indices")
    if not x.index.is_monotonic_increasing or x.index.has_duplicates:
        raise ValueError("walk-forward inputs must have unique, increasing dates")
    folds = iter_walk_forward_folds(
        len(x),
        initial_train_size=validation_config.initial_train_size,
        test_size=validation_config.test_size,
        refit_frequency=validation_config.refit_frequency,
        embargo=validation_config.embargo,
        mode=validation_config.mode,
        rolling_window=validation_config.rolling_window,
    )
    prediction_parts: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    importance_parts: list[pd.Series] = []
    permutation_values = pd.Series(dtype=float)
    tried = 1
    for fold in folds:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("run cancellation requested at a walk-forward fold boundary")
        train_positions = fold.train_indices
        test_positions = fold.test_indices
        train_x = x.iloc[train_positions]
        test_x = x.iloc[test_positions]
        train_y = y.iloc[train_positions]
        test_y = y.iloc[test_positions]
        test_returns = realized_returns.iloc[test_positions]
        fold_metadata = {
            "ticker": ticker,
            "fold": fold.number,
            "train_start": train_x.index.min().isoformat(),
            "train_end": train_x.index.max().isoformat(),
            "test_start": test_x.index.min().isoformat(),
            "test_end": test_x.index.max().isoformat(),
            "embargo": validation_config.embargo,
        }
        if events is not None and events.bus.subscriber_count:
            events.emit("fold_started", fold_metadata, stage="validation", critical=True)
        model_settings = model_config
        if validation_config.tune:
            if model_config.name != "random_forest":
                raise ValueError("nested tuning currently supports random_forest only")
            tuned, candidate_count = tune_random_forest(
                train_x,
                train_y,
                task=model_config.task,
                inner_splits=validation_config.inner_splits,
                embargo=validation_config.embargo,
                random_state=model_config.random_seed,
            )
            model_settings = model_config.model_copy(update=tuned)
            tried = max(tried, candidate_count)
        model = make_model(model_settings, events=events, ticker=ticker, cancel_event=cancel_event)
        model.fit(train_x, train_y)
        context_length = (
            model_config.lstm_window - 1
            if model_config.name == "lstm"
            else validation_config.embargo
        )
        context_start = max(0, int(test_positions[0]) - max(context_length, 1))
        context = x.iloc[context_start : int(test_positions[0])]
        if model_config.task == "classification":
            probability_up = _classification_probability(model, test_x, context)
            prediction = 2 * probability_up - 1
            hard_prediction = (probability_up > 0.5).astype(int)
        else:
            prediction = np.asarray(model.predict(test_x, context), dtype=float)
            probability_up = np.full(len(test_x), np.nan)
            hard_prediction = np.sign(prediction)
        benchmark = np.array(
            [float(realized_returns.iloc[: int(position)].mean()) for position in test_positions],
            dtype=float,
        )
        prediction_frame = pd.DataFrame(
            {
                "ticker": ticker,
                "prediction": prediction,
                "probability_up": probability_up,
                "actual_return": test_returns.to_numpy(dtype=float),
                "actual_label": test_y.to_numpy(dtype=float),
                "hard_prediction": hard_prediction,
                "benchmark_mean": benchmark,
                "fold": fold.number,
            },
            index=test_x.index,
        )
        prediction_parts.append(prediction_frame)
        fold_result = (
            classification_metrics(test_y, probability_up)
            if model_config.task == "classification"
            else prediction_metrics(test_returns, prediction, benchmark)
        )
        fold_result.update(fold_metadata)
        fold_rows.append(fold_result)
        importance_parts.append(model.feature_importance())
        if fold.number == len(folds):
            permutation_values = permutation_importance(
                model,
                test_x,
                test_y,
                repeats=3,
                seed=model_config.random_seed,
                context=context,
            )
        if events is not None and events.bus.subscriber_count:
            events.emit(
                "fold_finished",
                {**fold_result, "ticker": ticker},
                stage="validation",
                critical=True,
            )
            events.emit(
                "prediction_batch",
                {
                    "ticker": ticker,
                    "fold": fold.number,
                    "rows": len(prediction_frame),
                    "dates": [i.isoformat() for i in prediction_frame.index],
                },
                stage="validation",
                critical=True,
            )
    predictions = pd.concat(prediction_parts).sort_index()
    importance = pd.concat(importance_parts, axis=1).mean(axis=1).sort_values(ascending=False)
    return WalkForwardResult(
        predictions=predictions,
        fold_metrics=fold_rows,
        feature_importance=importance,
        permutation_importance=permutation_values,
        model_fits=len(folds),
        configurations_tried=tried,
    )
