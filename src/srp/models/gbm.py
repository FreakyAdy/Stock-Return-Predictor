"""Optional LightGBM estimator. Concept: docs/learn/05_models.md#gradient-boosting"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from srp.models.base import BaseModel


class LightGBMModel(BaseModel):
    """Optional tabular boosting baseline with training-only imputation."""

    def __init__(self, task: str = "regression", random_state: int = 42) -> None:
        super().__init__(task)
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise RuntimeError(
                "LightGBM is optional; install stock-return-predictor[lightgbm]"
            ) from exc
        estimator = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
        self.estimator = estimator(
            n_estimators=200,
            max_depth=-1,
            learning_rate=0.03,
            num_leaves=15,
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
        )
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)

    def fit(self, x: pd.DataFrame, y: pd.Series | np.ndarray) -> LightGBMModel:
        self.feature_names = list(x.columns)
        self.imputer.fit(x)
        self.estimator.fit(self.imputer.transform(x), np.asarray(y))
        self.classes_ = getattr(self.estimator, "classes_", None)
        return self

    def predict(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        return np.asarray(self.estimator.predict(self.imputer.transform(x)))

    def predict_proba(self, x: pd.DataFrame, context: pd.DataFrame | None = None) -> np.ndarray:
        if self.task != "classification":
            return super().predict_proba(x, context)
        return self.estimator.predict_proba(self.imputer.transform(x))

    def feature_importance(self) -> pd.Series:
        values = getattr(self.estimator, "feature_importances_", np.zeros(len(self.feature_names)))
        return pd.Series(values, index=self.feature_names, dtype=float).sort_values(ascending=False)
