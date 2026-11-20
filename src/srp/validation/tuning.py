"""Nested, train-window-only parameter search.

Concept: docs/learn/06_walk_forward_validation.md#nested-time-series-tuning
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline


def tune_random_forest(
    x: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    task: str,
    inner_splits: int = 3,
    embargo: int = 1,
    random_state: int = 42,
) -> tuple[dict[str, Any], int]:
    """Search only the supplied outer-training window using chronological inner folds."""
    if inner_splits < 2 or embargo < 0:
        raise ValueError("inner_splits must be at least 2 and embargo nonnegative")
    splitter = TimeSeriesSplit(n_splits=inner_splits, gap=embargo)
    estimator_class = RandomForestRegressor if task == "regression" else RandomForestClassifier
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", estimator_class(random_state=random_state, n_jobs=1, n_estimators=100)),
        ]
    )
    parameter_grid = {
        "model__n_estimators": [50, 100],
        "model__max_depth": [4, None],
        "model__min_samples_leaf": [5, 20],
        "model__max_features": ["sqrt", 0.5],
    }
    search = GridSearchCV(
        pipeline,
        parameter_grid,
        cv=splitter,
        scoring="neg_mean_squared_error" if task == "regression" else "accuracy",
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    search.fit(x, np.asarray(y))
    best = {name.removeprefix("model__"): value for name, value in search.best_params_.items()}
    return best, len(search.cv_results_["params"])
