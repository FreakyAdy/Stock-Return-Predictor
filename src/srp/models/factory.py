"""Model construction from validated settings.

Concept: docs/learn/05_models.md#shared-model-interface
"""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from srp.config import ModelConfig
from srp.events.bus import EventEmitter
from srp.models.base import BaseModel
from srp.models.baselines import BaselineModel
from srp.models.gbm import LightGBMModel
from srp.models.lstm import LSTMModel
from srp.models.random_forest import RandomForestModel


def make_model(
    config: ModelConfig,
    *,
    events: EventEmitter | None = None,
    ticker: str = "",
    cancel_event: threading.Event | None = None,
) -> BaseModel:
    """Construct a configured baseline, linear model, forest, GBM, or LSTM."""
    if config.name in {"zero", "mean", "momentum"}:
        return BaselineModel(config.name, config.task)
    if config.name in {"ridge", "logistic"}:
        from sklearn.linear_model import LogisticRegression, Ridge

        if config.name == "logistic":
            if config.task != "classification":
                raise ValueError("logistic model requires classification task")
            estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=config.random_seed)
        else:
            if config.task != "regression":
                raise ValueError("ridge model requires regression task")
            estimator = Ridge(alpha=10.0)
        return LinearModel(estimator, config.task)
    if config.name == "random_forest":
        return RandomForestModel(
            config.task,
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            max_features=config.max_features,
            random_state=config.random_seed,
            events=events,
            ticker=ticker,
            cancel_event=cancel_event,
        )
    if config.name == "lightgbm":
        return LightGBMModel(config.task, random_state=config.random_seed)
    if config.name == "lstm":
        return LSTMModel(config, events=events, ticker=ticker, cancel_event=cancel_event)
    raise ValueError(f"unsupported model name: {config.name}")


class LinearModel(BaseModel):
    """Train-only impute/standardize pipeline around Ridge or Logistic regression."""

    def __init__(self, estimator: object, task: str) -> None:
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        super().__init__(task)
        self.estimator = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), estimator
        )

    def fit(self, x: pd.DataFrame, y: pd.Series | np.ndarray) -> LinearModel:
        self.feature_names = list(x.columns)
        self.estimator.fit(x, y)
        self.classes_ = getattr(self.estimator[-1], "classes_", None)
        return self

    def predict(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        return self.estimator.predict(x)

    def predict_proba(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        if self.task != "classification":
            return super().predict_proba(x, context)
        return self.estimator.predict_proba(x)

    def feature_importance(self) -> pd.Series:
        estimator = self.estimator[-1]
        values = getattr(estimator, "coef_", None)
        if values is None:
            return pd.Series(0.0, index=self.feature_names, dtype=float)
        importance = abs(values).mean(axis=0) if np.ndim(values) > 1 else abs(values)
        return pd.Series(importance, index=self.feature_names, dtype=float).sort_values(
            ascending=False
        )
