"""Execution-aligned targets without feature lookahead.

Concept: docs/learn/04_leakage_and_lookahead.md#target-alignment
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_targets(
    prices: pd.DataFrame,
    dead_zone: float = 0.0,
    *,
    timing: str = "close_to_close",
) -> pd.DataFrame:
    """Create the configured next-session executable return and sign labels.

    Classification labels are binary: zero for nonpositive returns and one for positive
    returns. When dead_zone is positive, tiny moves are unlabeled (NaN). For next-open
    execution the target is open(t+1)-to-close(t+1); otherwise it is close(t)-to-close(t+1).
    """
    if dead_zone < 0:
        raise ValueError("dead_zone must be nonnegative")
    if timing not in {"close_to_close", "next_open"}:
        raise ValueError("timing must be close_to_close or next_open")
    if "Close" not in prices:
        raise ValueError("prices must contain Close")
    close = pd.to_numeric(prices["Close"], errors="coerce")
    if (close.dropna() <= 0).any():
        raise ValueError("Close prices must be positive")
    if timing == "next_open":
        if "Open" not in prices:
            raise ValueError("next_open targets require Open prices")
        next_open = pd.to_numeric(prices["Open"], errors="coerce").shift(-1)
        future_return = np.log(close.shift(-1) / next_open)
    else:
        future_return = np.log(close.shift(-1) / close)
    classification = (future_return > 0).astype(float)
    if dead_zone > 0:
        classification.loc[future_return.abs() <= dead_zone] = np.nan
    return pd.DataFrame(
        {"target_return": future_return, "target_class": classification}, index=prices.index
    )
