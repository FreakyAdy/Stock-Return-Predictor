"""End-to-end reproducible stock return research pipeline.

Concept: docs/learn/11_engineering_practices.md#one-pipeline-many-interfaces
"""

from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from srp.backtest.engine import BacktestResult, equal_weight_portfolio, run_backtest
from srp.config import AppConfig
from srp.data.service import load_prices
from srp.data.validation import validate_data
from srp.events.emitters import stage_events
from srp.features.engineering import assemble_features
from srp.features.pipeline import split_features_target
from srp.montecarlo.bootstrap import confidence_intervals, run_bootstrap
from srp.montecarlo.permutation import circular_shift_test
from srp.montecarlo.sensitivity import sensitivity_grid
from srp.montecarlo.significance import deflated_sharpe, minimum_track_record_length
from srp.reporting.plots import save_equity_plot, save_fan_plot
from srp.reporting.report import render_markdown_report, save_report, write_metrics_json
from srp.reporting.session import RunSession, write_run_manifest
from srp.validation.metrics import classification_metrics, prediction_metrics
from srp.validation.walk_forward import WalkForwardResult, walk_forward_predict


@dataclass
class ResearchOutput:
    """Paths and headline data from a completed or deliberately partial run."""

    run_id: str
    run_dir: Path
    summary: dict[str, Any]
    portfolio: BacktestResult
    ticker_results: dict[str, BacktestResult]
    predictions: dict[str, pd.DataFrame]


class RunCancelled(RuntimeError):
    """Raised after the current model batch/fold is safely exited on request."""


def _save_frame(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(".tmp.parquet")
    frame.to_parquet(temp_path, engine="pyarrow", index=True)
    temp_path.replace(destination)


def _data_fingerprint(frame: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()


def _forward_simple_return(frame: pd.DataFrame, timing: str) -> pd.Series:
    if timing == "next_open":
        return frame["Close"].shift(-1) / frame["Open"].shift(-1) - 1
    return frame["Close"].shift(-1) / frame["Close"] - 1


def _asset_metrics(prediction: pd.DataFrame, task: str) -> dict[str, float | int | None]:
    if task == "classification":
        return classification_metrics(prediction["actual_label"], prediction["probability_up"])
    actual = prediction["actual_return"]
    forecast = prediction["prediction"]
    baseline = prediction["benchmark_mean"]
    result = prediction_metrics(actual, forecast, baseline)
    return result


def _write_validation_artifacts(
    session: RunSession,
    features: dict[str, pd.DataFrame],
    predictions: dict[str, pd.DataFrame],
    walks: dict[str, WalkForwardResult],
    ticker_metrics: dict[str, dict[str, float | int | None]],
    config: AppConfig,
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    validation_rows: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    importance_rows: list[pd.DataFrame] = []
    permutation_rows: list[pd.DataFrame] = []
    for ticker, frame in predictions.items():
        saved = frame.copy()
        saved["ticker"] = ticker
        saved.index.name = "date"
        all_predictions.append(saved.reset_index())
        validation_rows.append({"ticker": ticker, **ticker_metrics[ticker]})
        fold_rows.extend(walks[ticker].fold_metrics)
        importance_rows.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "feature": walks[ticker].feature_importance.index,
                    "importance": walks[ticker].feature_importance.to_numpy(),
                }
            )
        )
        permutation_rows.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "feature": walks[ticker].permutation_importance.index,
                    "importance": walks[ticker].permutation_importance.to_numpy(),
                }
            )
        )
        feature_frame = features[ticker].copy()
        feature_frame.index.name = "date"
        _save_frame(
            feature_frame, session.run_dir / "features" / f"{ticker.replace('^', '')}.parquet"
        )
        raw = frames[ticker]
        price_frame = raw.copy()
        price_frame.index.name = "date"
        _save_frame(price_frame, session.run_dir / "prices" / f"{ticker.replace('^', '')}.parquet")
        session.write_json(
            f"data/{ticker.replace('^', '')}.json",
            {
                "ticker": ticker,
                "rows": len(raw),
                "first_date": raw.index.min().isoformat() if len(raw) else None,
                "last_date": raw.index.max().isoformat() if len(raw) else None,
                "sha256": _data_fingerprint(raw),
            },
        )
    pred_frame = pd.concat(all_predictions, ignore_index=True)
    _save_frame(pred_frame.set_index(["ticker", "date"]), session.run_dir / "predictions.parquet")
    pd.DataFrame(fold_rows).to_csv(session.run_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(session.run_dir / "forecast_metrics.csv", index=False)
    pd.concat(importance_rows, ignore_index=True).to_csv(
        session.run_dir / "feature_importance.csv", index=False
    )
    pd.concat(permutation_rows, ignore_index=True).to_csv(
        session.run_dir / "permutation_importance.csv", index=False
    )
    return pd.DataFrame(validation_rows)


def _write_model_race(
    session: RunSession,
    config: AppConfig,
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    primary_backtest: BacktestResult,
    benchmark_prices: pd.DataFrame,
    events: Any,
) -> tuple[int, list[str]]:
    """Compare available forecasters on identical expanding walk-forward dates."""
    target_name = "target_class" if config.model.task == "classification" else "target_return"
    x, y = split_features_target(features, target=target_name)
    realized = features.loc[x.index, "target_return"].astype(float)
    candidates = [
        "zero",
        "mean",
        "momentum",
        "ridge" if config.model.task == "regression" else "logistic",
        "random_forest",
        "lightgbm",
        "lstm",
    ]
    available: list[str] = []
    unavailable: list[str] = []
    for name in dict.fromkeys([config.model.name, *candidates]):
        if name in {"lstm"} and importlib.util.find_spec("torch") is None:
            unavailable.append("lstm: optional torch dependency is not installed")
            continue
        if name == "lightgbm" and importlib.util.find_spec("lightgbm") is None:
            unavailable.append("lightgbm: optional lightgbm dependency is not installed")
            continue
        if name == "ridge" and config.model.task != "regression":
            continue
        if name == "logistic" and config.model.task != "classification":
            continue
        available.append(name)

    records: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for model_name in available:
        if session.cancel_event.is_set():
            raise InterruptedError("run cancellation requested between model-race contestants")
        if model_name == config.model.name:
            model_predictions = predictions.loc[:, :].copy()
            backtest = primary_backtest
        else:
            settings = config.model.model_copy(update={"name": model_name})
            walk = walk_forward_predict(
                x,
                y,
                realized,
                settings,
                config.validation.model_copy(update={"tune": False}),
                ticker=f"{config.data.benchmark}:{model_name}",
                events=events,
                cancel_event=session.cancel_event,
            )
            model_predictions = walk.predictions
            simple_returns = _forward_simple_return(
                benchmark_prices, config.backtest.timing
            ).reindex(model_predictions.index)
            simple_returns = simple_returns.fillna(np.expm1(model_predictions["actual_return"]))
            probabilities = (
                model_predictions["probability_up"]
                if config.model.task == "classification"
                else None
            )
            backtest = run_backtest(
                model_predictions["prediction"],
                simple_returns,
                config.backtest,
                probabilities_up=probabilities,
                daily_volatility=features.loc[model_predictions.index, "vol_20"],
                benchmark_returns=simple_returns,
                next_open_returns=simple_returns if config.backtest.timing == "next_open" else None,
                ticker=f"race:{model_name}",
            )
        daily = backtest.daily.copy()
        daily["date"] = daily.index
        daily["model"] = model_name
        daily["sharpe"] = backtest.metrics.get("sharpe")
        daily["cagr"] = backtest.metrics.get("cagr")
        daily["max_drawdown"] = backtest.metrics.get("max_drawdown")
        records.append(daily.reset_index(drop=True))
        summaries.append({"model": model_name, **backtest.metrics})
    race = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    race.to_csv(session.run_dir / "model_race.csv", index=False)
    session.write_json("model_race_metrics.json", summaries)
    session.write_json(
        "model_race_unavailable.json", {"skipped": unavailable, "available": available}
    )
    return len(available), unavailable


def execute_research(
    config: AppConfig,
    session: RunSession,
    *,
    prices: dict[str, pd.DataFrame] | None = None,
    run_statistics: bool = True,
) -> ResearchOutput:
    """Run data checks, feature generation, chronological forecasts, and evidence export.

    `prices` is an injection point for deterministic tests and external data sources.
    Normal command-line runs use the configured cache-first Yahoo downloader.
    """
    emitter = session.emitter
    try:
        if session.cancel_event.is_set():
            raise InterruptedError("run cancellation requested before pipeline start")
        write_run_manifest(session, config)
        session.emitter.emit(
            "run_started",
            {
                "tickers": config.data.tickers,
                "model": config.model.name,
                "run_dir": str(session.run_dir),
            },
            stage="run",
        )
        if prices is None:
            prices = load_prices(
                config.data.tickers,
                config.data.start_date,
                config.data.end_date,
                config.data.cache_dir,
                refresh=config.data.refresh,
                retries=config.data.retries,
                backoff_seconds=config.data.retry_backoff_seconds,
                events=emitter,
            )
        if session.cancel_event.is_set():
            raise InterruptedError("run cancellation requested after data loading")
        absent = set(config.data.tickers).difference(prices)
        if absent:
            raise ValueError(f"price input is missing configured tickers: {sorted(absent)}")
        prices = {ticker: prices[ticker].copy() for ticker in config.data.tickers}
        policy = config.data.validation_policy.value
        with stage_events(emitter, "data_validation"):
            frames, quality = validate_data(
                prices,
                min_history=config.data.min_history,
                absurd_return_threshold=config.data.absurd_return_threshold,
                policy=policy,  # type: ignore[arg-type]
            )
            session.write_json("data_quality.json", quality.to_dict())
            for issue in quality.issues:
                emitter.emit(
                    "validation_issue",
                    {
                        "ticker": issue.ticker,
                        "code": issue.code,
                        "severity": issue.severity.value,
                        "message": issue.message,
                        "date": issue.date,
                    },
                    stage="data_validation",
                )
        with stage_events(emitter, "feature_engineering"):
            feature_frames = assemble_features(
                frames,
                config.features,
                benchmark=config.data.benchmark,
                vix_ticker=config.data.vix_ticker,
                target_timing=config.backtest.timing,
                events=emitter,
            )
        walks: dict[str, WalkForwardResult] = {}
        prediction_frames: dict[str, pd.DataFrame] = {}
        ticker_forecast_metrics: dict[str, dict[str, float | int | None]] = {}
        ticker_backtests: dict[str, BacktestResult] = {}
        for ticker, feature_frame in feature_frames.items():
            if session.cancel_event.is_set():
                raise InterruptedError("run cancellation requested between ticker forecasts")
            target_column = (
                "target_class" if config.model.task == "classification" else "target_return"
            )
            x, y = split_features_target(feature_frame, target=target_column)
            realized_log = feature_frame.loc[x.index, "target_return"].astype(float)
            if x.shape[0] <= config.validation.initial_train_size + config.validation.embargo:
                raise ValueError(
                    f"{ticker} has {len(x)} usable rows, too few for the configured training window"
                )
            with stage_events(emitter, "walk_forward", metadata={"ticker": ticker}):
                walk = walk_forward_predict(
                    x,
                    y,
                    realized_log,
                    config.model,
                    config.validation,
                    ticker=ticker,
                    events=emitter,
                    cancel_event=session.cancel_event,
                )
            walks[ticker] = walk
            prediction = walk.predictions
            prediction_frames[ticker] = prediction
            ticker_forecast_metrics[ticker] = _asset_metrics(prediction, config.model.task)
            close_to_close = pd.Series(
                np.expm1(prediction["actual_return"].to_numpy(dtype=float)),
                index=prediction.index,
                name="realized_return",
            )
            forward_returns = _forward_simple_return(frames[ticker], config.backtest.timing)
            benchmark_forward = _forward_simple_return(
                frames[config.data.benchmark], config.backtest.timing
            )
            aligned_returns = forward_returns.reindex(prediction.index).fillna(close_to_close)
            aligned_benchmark = benchmark_forward.reindex(prediction.index).fillna(
                np.expm1(prediction["actual_return"]) if ticker == config.data.benchmark else 0.0
            )
            vol = feature_frame.loc[prediction.index, "vol_20"]
            probabilities = (
                prediction["probability_up"] if config.model.task == "classification" else None
            )
            backtest = run_backtest(
                prediction["prediction"],
                aligned_returns,
                config.backtest,
                probabilities_up=probabilities,
                daily_volatility=vol,
                benchmark_returns=aligned_benchmark,
                next_open_returns=aligned_returns
                if config.backtest.timing == "next_open"
                else None,
                events=emitter,
                ticker=ticker,
            )
            ticker_backtests[ticker] = backtest
            _save_frame(
                backtest.daily,
                session.run_dir / "backtests" / f"{ticker.replace('^', '')}_daily.parquet",
            )
            backtest.trade_log.to_csv(
                session.run_dir / "backtests" / f"{ticker.replace('^', '')}_trades.csv", index=False
            )
        validation_table = _write_validation_artifacts(
            session,
            feature_frames,
            prediction_frames,
            walks,
            ticker_forecast_metrics,
            config,
            frames,
        )
        race_count = 0
        race_unavailable: list[str] = []
        if run_statistics:
            with stage_events(emitter, "model_race", metadata={"ticker": config.data.benchmark}):
                race_count, race_unavailable = _write_model_race(
                    session,
                    config,
                    feature_frames[config.data.benchmark],
                    prediction_frames[config.data.benchmark],
                    ticker_backtests[config.data.benchmark],
                    frames[config.data.benchmark],
                    emitter,
                )
        portfolio = equal_weight_portfolio(ticker_backtests)
        _save_frame(portfolio.daily, session.run_dir / "portfolio_daily.parquet")
        portfolio.trade_log.to_csv(session.run_dir / "portfolio_trades.csv", index=False)
        write_metrics_json(portfolio.metrics, session.run_dir / "portfolio_metrics.json")
        write_metrics_json(ticker_forecast_metrics, session.run_dir / "forecast_metrics.json")
        mc_intervals: pd.DataFrame | None = None
        bootstrap_result = None
        significance: dict[str, Any] | None = None
        permutation_summary: dict[str, Any] = {}
        sensitivity_result = pd.DataFrame()
        if run_statistics:
            with stage_events(
                emitter, "bootstrap", metadata={"resamples": config.monte_carlo.n_resamples}
            ):
                bootstrap_result = run_bootstrap(
                    portfolio.daily["net_return"],
                    portfolio.daily["benchmark_return"],
                    resamples=config.monte_carlo.n_resamples,
                    seed=config.monte_carlo.seed,
                    block_length=config.monte_carlo.block_length,
                    events=emitter,
                    cancel_event=session.cancel_event,
                )
            mc_intervals = confidence_intervals(bootstrap_result)
            mc_dir = session.run_dir / "monte_carlo"
            mc_dir.mkdir(exist_ok=True)
            _save_frame(bootstrap_result.stationary_metrics, mc_dir / "stationary_metrics.parquet")
            _save_frame(bootstrap_result.circular_metrics, mc_dir / "circular_metrics.parquet")
            _save_frame(bootstrap_result.paired_differences, mc_dir / "paired_differences.parquet")
            _save_frame(bootstrap_result.fan_chart, mc_dir / "wealth_fan.parquet")
            mc_intervals.to_csv(mc_dir / "confidence_intervals.csv")
            session.write_json("monte_carlo/block_lengths.json", bootstrap_result.block_lengths)
            trial_count = sum(walk.configurations_tried for walk in walks.values()) + race_count
            try:
                significance = deflated_sharpe(
                    portfolio.daily["net_return"],
                    trials=max(1, trial_count),
                )
            except ValueError as exc:
                significance = {"available": False, "reason": str(exc)}
            significance = dict(significance)
            try:
                min_track_length = minimum_track_record_length(portfolio.daily["net_return"])
                significance["minimum_track_record_length"] = min_track_length
                significance["minimum_track_record_length_is_infinite"] = bool(
                    np.isinf(min_track_length)
                )
            except ValueError as exc:
                significance["minimum_track_record_length_reason"] = str(exc)
            session.write_json("monte_carlo/significance.json", significance)
            for ticker, result in ticker_backtests.items():
                permuted = circular_shift_test(
                    result.daily["position"],
                    result.daily["realized_return"],
                    config.backtest,
                    resamples=config.monte_carlo.permutation_resamples,
                    seed=config.monte_carlo.seed,
                    events=emitter,
                    cancel_event=session.cancel_event,
                )
                permutation_summary[ticker] = {
                    "observed_sharpe": permuted.observed_sharpe,
                    "p_value": permuted.p_value,
                    "resamples": len(permuted.null_sharpes),
                    "null_sharpe_95th_percentile": float(np.quantile(permuted.null_sharpes, 0.95)),
                }
            session.write_json("monte_carlo/permutation_tests.json", permutation_summary)
            benchmark_ticker = config.data.benchmark
            refit_predictions: dict[int, pd.Series] = {}
            sensitivity_frame = feature_frames[benchmark_ticker]
            sensitivity_target = (
                "target_class" if config.model.task == "classification" else "target_return"
            )
            sensitivity_x, sensitivity_y = split_features_target(
                sensitivity_frame, target=sensitivity_target
            )
            sensitivity_realized = sensitivity_frame.loc[sensitivity_x.index, "target_return"]
            for frequency in config.monte_carlo.sensitivity_refit_frequencies:
                validation = config.validation.model_copy(update={"refit_frequency": frequency})
                candidate = walk_forward_predict(
                    sensitivity_x,
                    sensitivity_y,
                    sensitivity_realized,
                    config.model,
                    validation,
                    ticker=benchmark_ticker,
                    events=emitter,
                    cancel_event=session.cancel_event,
                )
                refit_predictions[frequency] = candidate.predictions["prediction"]
            benchmark_prediction = prediction_frames[benchmark_ticker]
            sensitivity_result = sensitivity_grid(
                refit_predictions,
                pd.Series(
                    np.expm1(benchmark_prediction["actual_return"].to_numpy(dtype=float)),
                    index=benchmark_prediction.index,
                ),
                pd.Series(
                    np.expm1(benchmark_prediction["actual_return"].to_numpy(dtype=float)),
                    index=benchmark_prediction.index,
                ),
                config.backtest,
                costs_bps=config.monte_carlo.sensitivity_costs_bps,
                thresholds=config.monte_carlo.sensitivity_thresholds,
                events=emitter,
                cancel_event=session.cancel_event,
            )
            sensitivity_result.to_csv(
                session.run_dir / "monte_carlo" / "sensitivity.csv", index=False
            )
        summary: dict[str, Any] = {
            "run_id": session.run_id,
            "run_dir": str(session.run_dir.resolve()),
            "created_at_utc": datetime.now(UTC).isoformat(),
            "tickers": list(feature_frames),
            "model": config.model.name,
            "task": config.model.task,
            "first_date": min(str(frame.index.min().date()) for frame in frames.values()),
            "last_date": max(str(frame.index.max().date()) for frame in frames.values()),
            "observations": int(portfolio.metrics["observations"] or 0),
            "model_fits": int(sum(walk.model_fits for walk in walks.values())),
            "configurations_tried": int(sum(walk.configurations_tried for walk in walks.values())),
            "data_fingerprints": {
                ticker: _data_fingerprint(frame) for ticker, frame in frames.items()
            },
            "statistics_completed": run_statistics,
            "model_race_models": race_count,
            "model_race_unavailable": race_unavailable,
            "bootstrap_paths": config.monte_carlo.n_resamples if run_statistics else 0,
            "portfolio_metrics": portfolio.metrics,
            "sharpe_inference": significance,
            "permutation_tests": permutation_summary,
            "sensitivity_cells": len(sensitivity_result),
        }
        session.write_json("summary.json", summary)
        if mc_intervals is not None and bootstrap_result is not None:
            save_fan_plot(
                bootstrap_result.fan_chart,
                portfolio.daily["equity_curve"],
                session.run_dir / "figures" / "wealth_fan.html",
            )
        save_equity_plot(portfolio.daily, session.run_dir / "figures" / "equity_curve.html")
        markdown = render_markdown_report(
            summary,
            model_metrics=portfolio.metrics,
            bootstrap_intervals=mc_intervals,
            validation_rows=validation_table,
            significance=significance,
            permutation_results=permutation_summary,
            sensitivity_rows=sensitivity_result,
        )
        save_report(markdown, session.run_dir / "report")
        emitter.emit(
            "metrics_update",
            {"portfolio": portfolio.metrics, "forecast": ticker_forecast_metrics},
            stage="reporting",
        )
        emitter.emit("run_finished", summary, stage="run")
        return ResearchOutput(
            session.run_id,
            session.run_dir,
            summary,
            portfolio,
            ticker_backtests,
            prediction_frames,
        )
    except InterruptedError as exc:
        if not session.cancel_event.is_set():
            raise
        session.write_json(
            "cancelled.json",
            {"reason": str(exc), "cancelled_at": datetime.now(UTC).isoformat()},
        )
        emitter.emit(
            "run_finished",
            {"status": "cancelled", "reason": str(exc), "run_id": session.run_id},
            stage="run",
        )
        raise RunCancelled(str(exc)) from exc
    except Exception as exc:
        session.write_json(
            "failure.json",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "failed_at": datetime.now(UTC).isoformat(),
            },
        )
        emitter.emit(
            "run_failed",
            {"error_type": type(exc).__name__, "error": str(exc)},
            stage="run",
        )
        raise
