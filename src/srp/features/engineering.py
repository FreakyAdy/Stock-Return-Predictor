"""Backward-looking stationary feature families.

Concept: docs/learn/03_features.md#lagged-returns
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from srp.config import FeatureConfig
from srp.events.bus import EventEmitter
from srp.events.emitters import stage_events
from srp.features.targets import build_targets

EPSILON = 1e-12


def _rolling_zscore(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """Standardize a value against its trailing sample only."""
    minimum = min_periods if min_periods is not None else max(10, window // 2)
    mean = series.rolling(window, min_periods=minimum).mean()
    std = series.rolling(window, min_periods=minimum).std(ddof=1)
    return (series - mean) / std.replace(0, np.nan)


def _rsi(close: pd.Series, window: int) -> pd.Series:
    """Wilder-smoothed relative strength index in the range 0 to 100."""
    delta = close.diff()
    gains = delta.clip(lower=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    losses = -delta.clip(upper=0).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    ratio = gains / losses.replace(0, np.nan)
    rsi = 100 - 100 / (1 + ratio)
    rsi = rsi.mask((losses == 0) & (gains > 0), 100)
    return rsi.mask((losses == 0) & (gains == 0), 50)


def _context_series(
    source: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    *,
    lag_one_session: bool,
) -> pd.Series | None:
    if source is None or "Close" not in source:
        return None
    close = pd.to_numeric(source["Close"], errors="coerce").copy()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    if lag_one_session:
        close = close.shift(1)
    return close.reindex(dates).ffill()


def engineer_features(
    prices: pd.DataFrame,
    ticker: str,
    *,
    benchmark_prices: pd.DataFrame | None = None,
    vix_prices: pd.DataFrame | None = None,
    config: FeatureConfig | None = None,
    target_timing: str = "close_to_close",
) -> pd.DataFrame:
    """Build backward-looking features and aligned targets for one ticker.

    All input OHLC values are expected to come from an adjusted daily-price download.
    Raw price levels are represented only by normalized distances or trailing z-scores.
    """
    settings = config or FeatureConfig()
    required = {"Open", "High", "Low", "Close", "Volume"}
    if required.difference(prices.columns):
        raise ValueError(f"prices missing columns: {sorted(required.difference(prices.columns))}")
    frame = prices.copy().sort_index()
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    if frame.index.has_duplicates:
        frame = frame.loc[~frame.index.duplicated(keep="last")]
    open_price = pd.to_numeric(frame["Open"], errors="coerce")
    high = pd.to_numeric(frame["High"], errors="coerce")
    low = pd.to_numeric(frame["Low"], errors="coerce")
    close = pd.to_numeric(frame["Close"], errors="coerce")
    volume = pd.to_numeric(frame["Volume"], errors="coerce").clip(lower=0)
    log_return = np.log(close).diff()
    out = pd.DataFrame(index=frame.index)

    # Lagged close-to-close returns, with lag 1 denoting the return ending at t.
    for lag in range(1, settings.return_lags + 1):
        out[f"ret_lag_{lag}"] = log_return.shift(lag - 1)

    # Normalized trend distance and crossover features; no nominal price level enters X.
    for window in (5, 20, 50, 200):
        average = close.rolling(window, min_periods=window).mean()
        out[f"price_sma_{window}"] = close / average - 1
    for window in (12, 26, 50):
        average = close.ewm(span=window, min_periods=window, adjust=False).mean()
        out[f"price_ema_{window}"] = close / average - 1
    for short, long in ((5, 20), (20, 50), (50, 200)):
        sma_short = close.rolling(short, min_periods=short).mean()
        sma_long = close.rolling(long, min_periods=long).mean()
        out[f"sma_cross_{short}_{long}"] = sma_short / sma_long - 1

    # Return volatility and range-based estimators use trailing bars through close t.
    for window in (5, 10, 20, 60):
        out[f"vol_{window}"] = log_return.rolling(window, min_periods=window).std(ddof=1)
    out["vol_ratio_5_20"] = out["vol_5"] / out["vol_20"].replace(0, np.nan)
    out["vol_ratio_20_60"] = out["vol_20"] / out["vol_60"].replace(0, np.nan)
    log_hl = np.log(high / low)
    log_co = np.log(close / open_price)
    parkinson_var = log_hl.pow(2).rolling(20, min_periods=20).mean() / (4 * np.log(2))
    gk_bar = 0.5 * log_hl.pow(2) - (2 * np.log(2) - 1) * log_co.pow(2)
    out["range_parkinson_20"] = np.sqrt(parkinson_var.clip(lower=0))
    out["range_garman_klass_20"] = np.sqrt(gk_bar.rolling(20, min_periods=20).mean().clip(lower=0))

    # Momentum and mean reversion are expressed as cumulative returns or normalized gaps.
    for window in (5, 10, 20, 60, 120):
        out[f"mom_{window}"] = np.expm1(log_return.rolling(window, min_periods=window).sum())
    out["rsi_14"] = _rsi(close, 14) / 100
    ema_12 = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, min_periods=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, min_periods=9, adjust=False).mean()
    out["macd_norm"] = macd / close
    out["macd_signal_norm"] = macd_signal / close
    out["macd_hist_norm"] = (macd - macd_signal) / close
    bollinger_mean = close.rolling(20, min_periods=20).mean()
    bollinger_std = close.rolling(20, min_periods=20).std(ddof=1)
    out["bollinger_pct_b"] = (close - (bollinger_mean - 2 * bollinger_std)) / (
        4 * bollinger_std.replace(0, np.nan)
    )
    for window in (20, 60):
        out[f"price_z_{window}"] = _rolling_zscore(close, window)
        out[f"rolling_skew_{window}"] = log_return.rolling(window, min_periods=window).skew()
        out[f"rolling_kurtosis_{window}"] = log_return.rolling(window, min_periods=window).kurt()

    # Volume and notional activity are normalized to trailing levels.
    log_volume = np.log1p(volume)
    dollar_volume = close * volume
    log_dollar_volume = np.log1p(dollar_volume)
    for window in (20, 60):
        out[f"volume_z_{window}"] = _rolling_zscore(log_volume, window)
        volume_mean = volume.rolling(window, min_periods=window).mean()
        out[f"volume_ratio_{window}"] = volume / volume_mean.replace(0, np.nan)
        dollar_z = _rolling_zscore(log_dollar_volume, window)
        out[f"dollar_volume_z_{window}"] = dollar_z
    signed_volume = np.sign(log_return).fillna(0) * volume
    out["obv_change_20"] = signed_volume.rolling(20, min_periods=20).sum() / volume.rolling(
        20, min_periods=20
    ).sum().replace(0, np.nan)

    # Market context is lagged one session for NSE listings because US closes later.
    nse_asset = ticker.upper().endswith(".NS")
    spy_close = _context_series(benchmark_prices, frame.index, lag_one_session=nse_asset)
    if spy_close is not None and ticker.upper() != "SPY":
        spy_return = np.log(spy_close).diff()
        out["spy_return_1"] = spy_return
        for window in (5, 20):
            out[f"spy_vol_{window}"] = spy_return.rolling(window, min_periods=window).std(ddof=1)
        aligned_returns = pd.concat([log_return.rename("asset"), spy_return.rename("spy")], axis=1)
        covariance = (
            aligned_returns["asset"].rolling(60, min_periods=20).cov(aligned_returns["spy"])
        )
        benchmark_variance = aligned_returns["spy"].rolling(60, min_periods=20).var(ddof=1)
        out["beta_spy_60"] = covariance / benchmark_variance.replace(0, np.nan)
        out["corr_spy_60"] = (
            aligned_returns["asset"].rolling(60, min_periods=20).corr(aligned_returns["spy"])
        )
    vix_close = _context_series(vix_prices, frame.index, lag_one_session=nse_asset)
    if vix_close is not None and (vix_close.dropna() > 0).any():
        log_vix = np.log(vix_close.where(vix_close > 0))
        out["vix_level_z_252"] = _rolling_zscore(log_vix, 252, min_periods=60)
        out["vix_change_1"] = log_vix.diff()
        out["vix_change_5"] = log_vix.diff(5)

    # Cyclical date features; turn-of-month marks the first/last three calendar days.
    weekday = frame.index.dayofweek.to_numpy()
    month = frame.index.month.to_numpy()
    day = frame.index.day.to_numpy()
    days_in_month = frame.index.days_in_month.to_numpy()
    out["dow_sin"] = np.sin(2 * np.pi * weekday / 5)
    out["dow_cos"] = np.cos(2 * np.pi * weekday / 5)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    day_angle = 2 * np.pi * (day - 1) / days_in_month
    out["month_day_sin"] = np.sin(day_angle)
    out["month_day_cos"] = np.cos(day_angle)
    out["turn_of_month"] = ((day <= 3) | (days_in_month - day < 3)).astype(float)

    if settings.warmup:
        out.iloc[: settings.warmup] = np.nan
    targets = build_targets(frame, settings.dead_zone, timing=target_timing)
    return pd.concat([out.replace([np.inf, -np.inf], np.nan), targets], axis=1)


def assemble_features(
    prices: dict[str, pd.DataFrame],
    config: FeatureConfig | None = None,
    *,
    benchmark: str = "SPY",
    vix_ticker: str = "^VIX",
    target_timing: str = "close_to_close",
    events: EventEmitter | None = None,
) -> dict[str, pd.DataFrame]:
    """Build aligned feature/target frames for all non-context assets in a price map."""
    benchmark_data = prices.get(benchmark)
    vix_data = prices.get(vix_ticker)
    assets = [ticker for ticker in prices if ticker != vix_ticker]
    if not assets:
        raise ValueError("no predictive assets remain after removing the VIX context ticker")
    result: dict[str, pd.DataFrame] = {}
    active_events = events if events is not None and events.bus.subscriber_count else None
    with stage_events(active_events, "features", metadata={"assets": assets}):
        for ticker in assets:
            features = engineer_features(
                prices[ticker],
                ticker,
                benchmark_prices=benchmark_data,
                vix_prices=vix_data,
                config=config,
                target_timing=target_timing,
            )
            result[ticker] = features
            if active_events is not None:
                usable = features.dropna(subset=["target_return"])
                active_events.emit(
                    "feature_batch_computed",
                    {
                        "ticker": ticker,
                        "rows": len(features),
                        "feature_count": len(features.columns) - 2,
                        "feature_names": [
                            c for c in features.columns if not c.startswith("target_")
                        ],
                        "latest_date": features.index.max().isoformat() if len(features) else None,
                        "latest_values": usable.iloc[-1]
                        .drop(labels=["target_return", "target_class"], errors="ignore")
                        .to_dict()
                        if len(usable)
                        else {},
                    },
                    stage="features",
                    critical=True,
                )
    return result
