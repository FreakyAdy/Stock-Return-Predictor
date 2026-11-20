"""Explicit close-to-close target alignment. Concept: docs/learn/04_leakage_and_lookahead.md#target-alignment"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_targets(prices: pd.DataFrame, dead_zone: float = 0.0) -> pd.DataFrame:
    """Create r(t+1) from close(t) and close(t+1), plus sign labels.

    Classification labels are -1, 0, +1. When dead_zone is positive, samples with
    an absolute next-session return no greater than the threshold are unlabeled (NaN).
    """
    if dead_zone < 0:
        raise ValueError("dead_zone must be nonnegative")
    if "Close" not in prices:
        raise ValueError("prices must contain Close")
    close = pd.to_numeric(prices["Close"], errors="coerce")
    if (close.dropna() <= 0).any():
        raise ValueError("Close prices must be positive")
    future_return = np.log(close.shift(-1) / close)
    classification = np.sign(future_return).astype(float)
    if dead_zone > 0:
        classification.loc[future_return.abs() <= dead_zone] = np.nan
    return pd.DataFrame({"target_return": future_return, "target_class": classification}, index=prices.index)
