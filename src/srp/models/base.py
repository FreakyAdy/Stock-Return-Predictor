"""Common prediction interface and train-only preprocessing.

Concept: docs/learn/05_models.md#shared-model-interface
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Common fit/predict/probability/importance/save interface for all estimators."""

    def __init__(self, task: str = "regression") -> None:
        if task not in {"regression", "classification"}:
            raise ValueError("task must be regression or classification")
        self.task = task
        self.feature_names: list[str] = []
        self.classes_: np.ndarray | None = None

    @abstractmethod
    def fit(self, x: pd.DataFrame, y: pd.Series | np.ndarray) -> BaseModel:
        """Fit using only the provided training observations."""

    @abstractmethod
    def predict(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        """Return point predictions for the supplied dates."""

    def predict_proba(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        """Return class probabilities when supported by the estimator."""
        raise NotImplementedError(f"{type(self).__name__} does not provide probabilities")

    @abstractmethod
    def feature_importance(self) -> pd.Series:
        """Return model-specific importance in input-column order."""

    def save(self, path: str | Path) -> Path:
        """Persist a fitted model with joblib and return its path."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)
        return destination

    @staticmethod
    def load(path: str | Path) -> BaseModel:
        """Load a model bundle written by BaseModel.save."""
        model = joblib.load(path)
        if not isinstance(model, BaseModel):
            raise TypeError("saved object is not an srp BaseModel")
        return model


def permutation_importance(
    model: BaseModel,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    repeats: int = 5,
    seed: int = 42,
    context: pd.DataFrame | None = None,
) -> pd.Series:
    """Measure held-out score loss after independently shuffling each feature."""
    if repeats < 1 or x.empty:
        raise ValueError("permutation importance requires rows and at least one repeat")
    rng = np.random.default_rng(seed)
    actual = y.to_numpy()
    if model.task == "regression":
        baseline = float(np.mean((actual - model.predict(x, context)) ** 2))

        def score(target: np.ndarray, pred: np.ndarray) -> float:
            return float(np.mean((target - pred) ** 2))
    else:
        baseline = float(np.mean(model.predict(x, context) == actual))

        def score(target: np.ndarray, pred: np.ndarray) -> float:
            return float(np.mean(target == pred))

    result: dict[str, float] = {}
    for column in x.columns:
        differences = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            result_prediction = model.predict(shuffled, context)
            if model.task == "regression":
                differences.append(score(actual, result_prediction) - baseline)
            else:
                differences.append(baseline - score(actual, result_prediction))
        result[column] = float(np.mean(differences))
    return pd.Series(result, dtype=float).sort_values(ascending=False)
