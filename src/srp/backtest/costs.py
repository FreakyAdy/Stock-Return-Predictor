"""Turnover costs, borrow, and financing.

Concept: docs/learn/07_signals_and_backtesting.md#turnover-commissions-and-slippage
"""

from __future__ import annotations

import pandas as pd

from srp.config import BacktestConfig


def transaction_costs(positions: pd.Series, config: BacktestConfig) -> pd.DataFrame:
    """Calculate nonnegative trading, borrow, and leverage financing costs per date."""
    if positions.isna().any():
        raise ValueError("positions must be finite")
    previous = positions.shift(1).fillna(0.0)
    turnover = (positions - previous).abs()
    commission = turnover * config.commission_bps / 10_000
    slippage = turnover * config.slippage_bps / 10_000
    borrow = positions.clip(upper=0).abs() * config.borrow_annual_rate / 252
    financing = (positions.abs() - 1).clip(lower=0) * config.financing_annual_rate / 252
    return pd.DataFrame(
        {
            "turnover": turnover,
            "commission": commission,
            "slippage": slippage,
            "borrow": borrow,
            "financing": financing,
            "cost_total": commission + slippage + borrow + financing,
        },
        index=positions.index,
    )
