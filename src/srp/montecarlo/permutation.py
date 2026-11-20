"""Circular-shift null test preserving marginal series structure.

Concept: docs/learn/10_significance.md#circular-shift-null
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd

from srp.config import BacktestConfig
from srp.events.bus import EventEmitter


@dataclass(frozen=True)
class PermutationResult:
    observed_sharpe: float
    p_value: float
    null_sharpes: np.ndarray
    shifts: np.ndarray


def _sharpe(values: np.ndarray, annualization: int) -> float:
    std = float(np.std(values, ddof=1))
    if std == 0:
        return 0.0
    return float(np.mean(values) / std * np.sqrt(annualization))


def circular_shift_test(
    positions: pd.Series,
    realized_returns: pd.Series,
    config: BacktestConfig,
    *,
    resamples: int = 1_000,
    seed: int = 2026,
    annualization: int = 252,
    events: EventEmitter | None = None,
    cancel_event: threading.Event | None = None,
) -> PermutationResult:
    """Test alignment skill by shifting positions against the realized returns.

    This is an exploratory randomization test for a fixed, already selected
    signal. It does not correct for trying many strategies or parameter sets.
    """
    if not positions.index.equals(realized_returns.index):
        raise ValueError("positions and returns must have identical indices")
    p = positions.to_numpy(dtype=float)
    r = realized_returns.to_numpy(dtype=float)
    if p.size < 4 or not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError("permutation test needs at least four finite pairs")
    if resamples < 100:
        raise ValueError("at least 100 circular shifts are required")
    observed_net = _net_returns(p, r, config)
    observed = _sharpe(observed_net, annualization)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(1, p.size, size=resamples)
    null = np.empty(resamples, dtype=float)
    for i, shift in enumerate(shifts):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("run cancellation requested during circular-shift test")
        shifted_positions = np.roll(p, int(shift))
        null[i] = _sharpe(_net_returns(shifted_positions, r, config), annualization)
        if events is not None and (i + 1) % max(1, resamples // 100) == 0:
            events.emit(
                "null_sample",
                {"completed": i + 1, "total": resamples, "sharpe": float(null[i])},
                stage="monte_carlo",
                critical=False,
            )
    p_value = float((1 + np.sum(null >= observed)) / (resamples + 1))
    return PermutationResult(observed, p_value, null, shifts)


def _net_returns(positions: np.ndarray, returns: np.ndarray, config: BacktestConfig) -> np.ndarray:
    prior = np.r_[0.0, positions[:-1]]
    turnover = np.abs(positions - prior)
    commission_slippage = turnover * (config.commission_bps + config.slippage_bps) / 10_000
    borrow = np.maximum(-positions, 0) * config.borrow_annual_rate / 252
    financing = np.maximum(np.abs(positions) - 1, 0) * config.financing_annual_rate / 252
    return positions * returns - commission_slippage - borrow - financing
