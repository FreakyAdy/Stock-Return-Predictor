"""Random forest model with impurity and event progress.

Concept: docs/learn/05_models.md#random-forest
"""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer

from srp.events.bus import EventEmitter
from srp.models.base import BaseModel


class RandomForestModel(BaseModel):
    """Train-only median imputation with deterministic warm-start tree batches."""

    def __init__(
        self,
        task: str = "regression",
        *,
        n_estimators: int = 150,
        max_depth: int | None = 6,
        min_samples_leaf: int = 20,
        max_features: str | float = "sqrt",
        random_state: int = 42,
        events: EventEmitter | None = None,
        ticker: str = "",
        cancel_event: threading.Event | None = None,
    ) -> None:
        super().__init__(task)
        if n_estimators < 10 or min_samples_leaf < 1:
            raise ValueError("random forest requires at least 10 trees and positive leaf size")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.events = events
        self.ticker = ticker
        self.cancel_event = cancel_event
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.estimator: RandomForestRegressor | RandomForestClassifier | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series | np.ndarray) -> RandomForestModel:
        self.feature_names = list(x.columns)
        values = self.imputer.fit_transform(x)
        labels = np.asarray(y)
        forest_type = RandomForestRegressor if self.task == "regression" else RandomForestClassifier
        estimator = forest_type(
            n_estimators=10,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
            bootstrap=True,
            oob_score=True,
            warm_start=True,
        )
        self.estimator = estimator
        batch_size = min(25, self.n_estimators)
        for tree_count in range(batch_size, self.n_estimators + batch_size, batch_size):
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise InterruptedError("run cancellation requested between tree batches")
            target_count = min(tree_count, self.n_estimators)
            estimator.set_params(n_estimators=target_count)
            estimator.fit(values, labels)
            if self.events is not None and self.events.bus.subscriber_count:
                self.events.emit(
                    "tree_progress",
                    {
                        "ticker": self.ticker,
                        "trees_built": target_count,
                        "trees_total": self.n_estimators,
                        "oob_score": float(estimator.oob_score_),
                    },
                    stage="training",
                )
        self.classes_ = getattr(estimator, "classes_", None)
        return self

    def predict(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("model must be fitted before prediction")
        return self.estimator.predict(self.imputer.transform(x))

    def predict_proba(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        if self.task != "classification" or self.estimator is None:
            return super().predict_proba(x, context)
        return self.estimator.predict_proba(self.imputer.transform(x))

    def feature_importance(self) -> pd.Series:
        if self.estimator is None or not hasattr(self.estimator, "feature_importances_"):
            return pd.Series(0.0, index=self.feature_names, dtype=float)
        return pd.Series(self.estimator.feature_importances_, index=self.feature_names).sort_values(
            ascending=False
        )
