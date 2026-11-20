"""Batched time-series bootstrap for portfolio and benchmark uncertainty.

Concept: docs/learn/09_monte_carlo.md#dependence-aware-bootstrap
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from srp.events.bus import EventEmitter

BootstrapMethod = Literal["stationary", "circular"]


@dataclass(frozen=True)
class BootstrapResult:
    """Bootstrap distributions, percentile intervals, and wealth fan chart."""

    stationary_metrics: pd.DataFrame
    circular_metrics: pd.DataFrame
    paired_differences: pd.DataFrame
    fan_chart: pd.DataFrame
    block_lengths: dict[str, int]


def optimal_block_lengths(values: np.ndarray) -> tuple[int, int]:
    """Estimate stationary and circular block lengths with the corrected PW rule.

    This is the Politis, White, and Patton plug-in estimator used by the arch
    project, including its 2009 correction. The selected mean block length is
    capped to keep enough independent starts in the observed sample.
    """
    x = np.asarray(values, dtype=float).reshape(-1)
    n = x.size
    if n < 20 or not np.isfinite(x).all():
        raise ValueError("block selection requires at least 20 finite observations")
    eps = x - x.mean()
    b_max = int(np.ceil(min(3 * np.sqrt(n), n / 3)))
    kn = max(5, int(np.log10(n)))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    cv = 2 * np.sqrt(np.log10(n) / n)
    acv = np.zeros(m_max + 1)
    abs_acorr = np.zeros(m_max + 1)
    opt_m: int | None = None
    for lag in range(m_max + 1):
        left = eps[lag:]
        right = eps[: n - lag]
        cross = float(left @ right)
        acv[lag] = cross / n
        v1 = float(left @ left)
        v2 = float(right @ right)
        abs_acorr[lag] = abs(cross) / np.sqrt(v1 * v2) if v1 > 0 and v2 > 0 else 0.0
        if lag >= kn and opt_m is None and np.all(abs_acorr[lag - kn : lag] < cv):
            opt_m = lag - kn
    m = min(max(2 * max(opt_m or 0, 1), 1), m_max)
    g = 0.0
    long_run_variance = acv[0]
    for lag in range(1, m + 1):
        weight = 1.0 if lag / m <= 0.5 else 2.0 * (1.0 - lag / m)
        g += 2.0 * weight * lag * acv[lag]
        long_run_variance += 2.0 * weight * acv[lag]
    if long_run_variance <= np.finfo(float).eps:
        return 1, 1
    numerator = 2 * g**2 * n
    stationary = (numerator / (2 * long_run_variance**2)) ** (1 / 3)
    circular = (numerator / ((4 / 3) * long_run_variance**2)) ** (1 / 3)
    return (
        int(np.clip(np.ceil(stationary), 1, b_max)),
        int(np.clip(np.ceil(circular), 1, b_max)),
    )


def _stationary_indices(rng: np.random.Generator, batch: int, n: int, block: int) -> np.ndarray:
    indices = np.empty((batch, n), dtype=np.int32)
    indices[:, 0] = rng.integers(0, n, size=batch)
    restart_probability = 1.0 / block
    for col in range(1, n):
        restart = rng.random(batch) < restart_probability
        new_start = rng.integers(0, n, size=batch)
        indices[:, col] = np.where(restart, new_start, (indices[:, col - 1] + 1) % n)
    return indices


def _circular_indices(rng: np.random.Generator, batch: int, n: int, block: int) -> np.ndarray:
    blocks_needed = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(batch, blocks_needed), dtype=np.int32)
    offsets = np.arange(block, dtype=np.int32)
    blocks = (starts[:, :, None] + offsets[None, None, :]) % n
    return blocks.reshape(batch, -1)[:, :n]


def _summarize_paths(samples: np.ndarray, annualization: int) -> pd.DataFrame:
    if (samples <= -1).any():
        raise ValueError("bootstrap samples include returns at or below -100%")
    equity = np.cumprod(1 + samples, axis=1)
    terminal = equity[:, -1]
    annual_factor = annualization / samples.shape[1]
    cagr = np.power(terminal, annual_factor) - 1
    means = samples.mean(axis=1)
    stds = samples.std(axis=1, ddof=1)
    sharpe = np.divide(
        means * np.sqrt(annualization),
        stds,
        out=np.full_like(means, np.nan),
        where=stds > 0,
    )
    peaks = np.maximum.accumulate(equity, axis=1)
    max_drawdown = np.min(equity / peaks - 1, axis=1)
    return pd.DataFrame(
        {"total_return": terminal - 1, "cagr": cagr, "sharpe": sharpe, "max_drawdown": max_drawdown}
    )


def run_bootstrap(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    resamples: int = 10_000,
    seed: int = 2026,
    block_length: int | None = None,
    batch_size: int = 128,
    annualization: int = 252,
    events: EventEmitter | None = None,
    cancel_event: threading.Event | None = None,
) -> BootstrapResult:
    """Estimate uncertainty from paired circular and stationary return paths.

    Identical sampled indices are applied to the strategy and benchmark, so the
    performance difference distribution preserves their observed pairing.
    Memory is bounded by `batch_size × observations`, not total resamples.
    """
    if not strategy_returns.index.equals(benchmark_returns.index):
        raise ValueError("strategy and benchmark returns must have identical indices")
    strategy = strategy_returns.to_numpy(dtype=float)
    benchmark = benchmark_returns.to_numpy(dtype=float)
    n = strategy.size
    if n < 20 or not np.isfinite(strategy).all() or not np.isfinite(benchmark).all():
        raise ValueError("bootstrap requires at least 20 paired finite observations")
    if resamples < 1 or batch_size < 1 or annualization < 1:
        raise ValueError("resamples, batch_size, and annualization must be positive")
    estimated_stationary, estimated_circular = optimal_block_lengths(strategy)
    stationary_block = int(block_length or estimated_stationary)
    circular_block = int(block_length or estimated_circular)
    if not 1 <= stationary_block <= n or not 1 <= circular_block <= n:
        raise ValueError("block_length must be between 1 and observations")
    rng = np.random.default_rng(seed)
    stationary_metrics: list[pd.DataFrame] = []
    circular_metrics: list[pd.DataFrame] = []
    paired_stationary: list[np.ndarray] = []
    paired_circular: list[np.ndarray] = []
    fan_capacity = min(resamples, 1_000)
    fan_reservoir = np.empty((fan_capacity, n), dtype=np.float64)
    fan_seen = 0
    for batch_number, start in enumerate(range(0, resamples, batch_size), start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("run cancellation requested between bootstrap batches")
        size = min(batch_size, resamples - start)
        for method, block, target, paired in (
            ("stationary", stationary_block, stationary_metrics, paired_stationary),
            ("circular", circular_block, circular_metrics, paired_circular),
        ):
            indices = (
                _stationary_indices(rng, size, n, block)
                if method == "stationary"
                else _circular_indices(rng, size, n, block)
            )
            strategy_sample = strategy[indices]
            benchmark_sample = benchmark[indices]
            target.append(_summarize_paths(strategy_sample, annualization))
            strategy_total = np.prod(1 + strategy_sample, axis=1) - 1
            benchmark_total = np.prod(1 + benchmark_sample, axis=1) - 1
            paired.append(strategy_total - benchmark_total)
            if method == "stationary":
                paths = np.cumprod(1 + strategy_sample, axis=1)
                for path in paths:
                    if fan_seen < fan_capacity:
                        fan_reservoir[fan_seen] = path
                    else:
                        replacement = int(rng.integers(0, fan_seen + 1))
                        if replacement < fan_capacity:
                            fan_reservoir[replacement] = path
                    fan_seen += 1
        if events is not None:
            accumulated_sharpes = pd.concat(stationary_metrics)["sharpe"].dropna()
            finite_paths = fan_reservoir[: min(fan_seen, fan_capacity)]
            fan_quantiles = np.quantile(finite_paths, [0.05, 0.50, 0.95], axis=0)
            point_step = max(1, n // 100)
            events.emit(
                "mc_progress",
                {
                    "completed": min(start + size, resamples),
                    "total": resamples,
                    "batch": batch_number,
                    "running_mean_sharpe": (
                        float(accumulated_sharpes.mean()) if len(accumulated_sharpes) else None
                    ),
                    "lower_sharpe": (
                        float(accumulated_sharpes.quantile(0.025))
                        if len(accumulated_sharpes)
                        else None
                    ),
                    "upper_sharpe": (
                        float(accumulated_sharpes.quantile(0.975))
                        if len(accumulated_sharpes)
                        else None
                    ),
                },
                stage="monte_carlo",
                critical=False,
            )
            events.emit(
                "mc_path_batch",
                {
                    "paths": size,
                    "observations": n,
                    "method": "stationary",
                    "fan_preview": [
                        {
                            "date": str(strategy_returns.index[index]),
                            "p05": float(fan_quantiles[0, index]),
                            "p50": float(fan_quantiles[1, index]),
                            "p95": float(fan_quantiles[2, index]),
                        }
                        for index in range(0, n, point_step)
                    ],
                },
                stage="monte_carlo",
                critical=False,
            )
    stationary_frame = pd.concat(stationary_metrics, ignore_index=True)
    circular_frame = pd.concat(circular_metrics, ignore_index=True)
    paired_frame = pd.DataFrame(
        {
            "stationary_total_return_difference": np.concatenate(paired_stationary),
            "circular_total_return_difference": np.concatenate(paired_circular),
        }
    )
    # Exact metric distributions are small; fan bands use a 1,000-path reservoir.
    path_quantiles = np.quantile(fan_reservoir, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
    fan = pd.DataFrame(
        path_quantiles.T,
        index=strategy_returns.index,
        columns=["p05", "p25", "p50", "p75", "p95"],
    )
    return BootstrapResult(
        stationary_frame,
        circular_frame,
        paired_frame,
        fan,
        {"stationary": stationary_block, "circular": circular_block},
    )


def confidence_intervals(
    result: BootstrapResult, *, confidence: float = 0.95, method: BootstrapMethod = "stationary"
) -> pd.DataFrame:
    """Percentile intervals for bootstrap performance statistics."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    samples = result.stationary_metrics if method == "stationary" else result.circular_metrics
    if method not in {"stationary", "circular"}:
        raise ValueError("method must be stationary or circular")
    alpha = 1 - confidence
    return pd.DataFrame(
        {
            "lower": samples.quantile(alpha / 2),
            "median": samples.median(),
            "upper": samples.quantile(1 - alpha / 2),
        }
    )
