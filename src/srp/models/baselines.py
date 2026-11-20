"""Interpretable zero, mean, and momentum baselines. Concept: docs/learn/05_models.md#baselines"""

from __future__ import annotations

import numpy as np
import pandas as pd

from srp.models.base import BaseModel


class BaselineModel(BaseModel):
    """A deterministic reference prediction fitted only to the supplied training labels."""

    def __init__(self, name: str, task: str = "regression") -> None:
        if name not in {"zero", "mean", "momentum"}:
            raise ValueError(f"unsupported baseline: {name}")
        super().__init__(task)
        self.name = name
        self.mean_: float = 0.0

    def fit(self, x: pd.DataFrame, y: pd.Series | np.ndarray) -> BaselineModel:
        self.feature_names = list(x.columns)
        labels = np.asarray(y, dtype=float)
        if labels.size == 0 or not np.isfinite(labels).all():
            raise ValueError("baseline requires finite training labels")
        self.mean_ = float(labels.mean())
        self.classes_ = np.array([0, 1]) if self.task == "classification" else None
        return self

    def predict_proba(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        if self.task != "classification":
            return super().predict_proba(x, context)
        if self.name == "zero":
            probability_up = np.full(len(x), 0.5)
        elif self.name == "mean":
            probability_up = np.full(len(x), np.clip(self.mean_, 0, 1))
        else:
            if "ret_lag_1" not in x:
                raise ValueError("momentum baseline requires ret_lag_1")
            probability_up = (x["ret_lag_1"].to_numpy() > 0).astype(float)
        return np.column_stack([1 - probability_up, probability_up])

    def predict(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        if self.task == "classification":
            return (self.predict_proba(x, context)[:, 1] > 0.5).astype(int)
        if self.name == "zero":
            return np.zeros(len(x), dtype=float)
        if self.name == "mean":
            return np.full(len(x), self.mean_, dtype=float)
        if "ret_lag_1" not in x:
            raise ValueError("momentum baseline requires ret_lag_1")
        return x["ret_lag_1"].to_numpy(dtype=float)

    def feature_importance(self) -> pd.Series:
        return pd.Series(0.0, index=self.feature_names, dtype=float)
