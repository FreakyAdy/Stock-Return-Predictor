"""Feature/target separation and fold-ready observations.

Concept: docs/learn/04_leakage_and_lookahead.md#target-feature-separation
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

TARGET_COLUMNS = frozenset({"target_return", "target_class"})
LEAK_NAME = re.compile(r"(^|[_-])(target|future|label|lead)([_-]|$)", flags=re.IGNORECASE)


def validate_feature_columns(
    feature_columns: list[str], target_columns: set[str] | None = None
) -> None:
    """Reject target labels and conventionally named future/label columns in model inputs."""
    forbidden = TARGET_COLUMNS | (target_columns or set())
    overlap = forbidden.intersection(feature_columns)
    suspicious = [name for name in feature_columns if LEAK_NAME.search(name)]
    if overlap or suspicious:
        names = sorted(set(overlap).union(suspicious))
        raise ValueError(f"target leakage detected in feature columns: {names}")


def split_features_target(
    frame: pd.DataFrame,
    *,
    target: str = "target_return",
) -> tuple[pd.DataFrame, pd.Series]:
    """Return finite feature rows aligned to the selected target without target columns in X."""
    if target not in TARGET_COLUMNS or target not in frame:
        raise ValueError(f"unsupported or missing target: {target}")
    columns = [column for column in frame.columns if column not in TARGET_COLUMNS]
    validate_feature_columns(columns)
    x = frame.loc[:, columns].replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(frame[target], errors="coerce")
    valid = x.notna().all(axis=1) & y.notna() & np.isfinite(y)
    return x.loc[valid].astype(float), y.loc[valid].astype(float)
