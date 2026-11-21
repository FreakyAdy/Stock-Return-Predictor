"""Append-only daily forecast observer. It has no broker or order-routing interface."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from srp.backtest.signals import prediction_to_position
from srp.config import AppConfig
from srp.data.service import load_prices
from srp.events.bus import EventEmitter
from srp.features.engineering import assemble_features
from srp.models.base import BaseModel
from srp.models.factory import make_model
from srp.reporting.session import git_revision
from srp.validation.walk_forward import walk_forward_predict

PriceFetcher = Callable[[], dict[str, pd.DataFrame]]


class LiveMarketObserver:
    """Poll adjusted daily bars, issue one forecast per session, and append outcomes."""

    def __init__(
        self,
        config: AppConfig,
        ticker: str,
        ledger_path: str | Path,
        emitter: EventEmitter,
        *,
        poll_seconds: int = 300,
        retrain_sessions: int = 21,
        fetcher: PriceFetcher | None = None,
    ) -> None:
        if poll_seconds < 300:
            raise ValueError("live market polling must be at least 300 seconds")
        if ticker not in config.data.tickers or ticker == config.data.vix_ticker:
            raise ValueError("live ticker must be a predictive asset in configured tickers")
        if retrain_sessions < 1:
            raise ValueError("retrain cadence must be at least one session")
        self.config = config
        self.ticker = ticker
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.emitter = emitter
        self.poll_seconds = poll_seconds
        self.retrain_sessions = retrain_sessions
        self.fetcher = fetcher
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._model: BaseModel | None = None
        self._model_version: str | None = None
        self._trained_through: pd.Timestamp | None = None
        self._state: dict[str, object] = {
            "enabled": True,
            "status": "starting",
            "ticker": ticker,
            "poll_seconds": poll_seconds,
            "retrain_sessions": retrain_sessions,
            "paper_only": True,
            "last_price": None,
            "last_update": None,
            "stale_seconds": None,
            "latest_prediction": None,
            "forward_observations": 0,
            "error": None,
        }

    def state(self) -> dict[str, object]:
        with self._lock:
            return dict(self._state)

    def stop(self) -> None:
        self._stop.set()

    def run_forever(self) -> None:
        """Poll until stopped, reporting recoverable data errors to run telemetry."""
        self._set(status="running")
        while not self._stop.is_set():
            try:
                self.poll_once()
            except InterruptedError:
                if self._stop.is_set():
                    break
                raise
            except Exception as exc:
                self._set(status="error", error=f"{type(exc).__name__}: {exc}")
                self.emitter.emit(
                    "log_line",
                    {"level": "ERROR", "message": f"Market poll failed: {exc}"},
                    stage="market",
                )
            self._stop.wait(self.poll_seconds)
        self._set(enabled=False, status="stopped")

    def _set(self, **updates: object) -> None:
        with self._lock:
            self._state.update(updates)

    def _fetch(self) -> dict[str, pd.DataFrame]:
        if self.fetcher is not None:
            return self.fetcher()
        return load_prices(
            self.config.data.tickers,
            self.config.data.start_date,
            date.today() + timedelta(days=1),
            self.config.data.cache_dir,
            refresh=True,
            retries=self.config.data.retries,
            backoff_seconds=self.config.data.retry_backoff_seconds,
            events=self.emitter,
        )

    def _append(self, record: dict[str, object]) -> None:
        with self.ledger_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

    def _ledger(self) -> tuple[set[str], list[dict[str, object]], set[str]]:
        prediction_dates: set[str] = set()
        predictions: list[dict[str, object]] = []
        outcomes: set[str] = set()
        if not self.ledger_path.is_file():
            return prediction_dates, predictions, outcomes
        with self.ledger_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("kind") == "prediction" and row.get("ticker") == self.ticker:
                    prediction_dates.add(str(row.get("timestamp", ""))[:10])
                    predictions.append(row)
                elif row.get("kind") == "outcome":
                    outcomes.add(str(row.get("prediction_id", "")))
        return prediction_dates, predictions, outcomes

    def poll_once(self, *, now: datetime | None = None) -> dict[str, object]:
        """Fetch current daily history, settle mature forecasts, then forecast a new close."""
        current_time = now or datetime.now(UTC)
        if current_time.tzinfo is None:
            raise ValueError("poll time must include a timezone")
        prices = self._fetch()
        if self.ticker not in prices:
            raise ValueError(f"live data response omitted {self.ticker}")
        frame = prices[self.ticker].dropna(subset=["Close"]).sort_index()
        if frame.empty:
            raise ValueError("live price history is empty")
        latest_date = pd.Timestamp(frame.index[-1]).normalize()
        market_status = self._market_status(current_time)
        exchange_date = current_time.astimezone(ZoneInfo("America/New_York")).date()
        latest_close = float(frame["Close"].iloc[-1])
        self.emitter.emit(
            "live_tick",
            {
                "ticker": self.ticker,
                "price": latest_close,
                "timestamp": current_time.isoformat(),
                "stale_seconds": max(
                    0.0,
                    (
                        current_time - latest_date.to_pydatetime().replace(tzinfo=UTC)
                    ).total_seconds(),
                ),
                "market_status": market_status,
            },
            stage="market",
        )
        features = assemble_features(
            prices,
            self.config.features,
            benchmark=self.config.data.benchmark,
            vix_ticker=self.config.data.vix_ticker,
            target_timing=self.config.backtest.timing,
            events=self.emitter,
        )[self.ticker]
        dates, historical_predictions, resolved = self._ledger()
        resolved_count = 0
        for prediction in historical_predictions:
            prediction_id = str(prediction.get("prediction_id", ""))
            prediction_date = pd.Timestamp(str(prediction.get("timestamp"))[:10])
            if prediction_id in resolved or prediction_date not in features.index:
                continue
            future_dates = frame.index[frame.index > prediction_date]
            if future_dates.empty:
                continue
            outcome_date = pd.Timestamp(future_dates[0]).normalize()
            if market_status == "market_open" and outcome_date.date() == exchange_date:
                # The current session's Yahoo daily close is still provisional.
                continue
            realized = features.loc[prediction_date, "target_return"]
            if pd.isna(realized):
                continue
            realized_return = float(np.expm1(float(realized)))
            outcome = {
                "kind": "outcome",
                "prediction_id": prediction_id,
                "ticker": self.ticker,
                "prediction_timestamp": prediction_date.date().isoformat(),
                "outcome_timestamp": outcome_date.date().isoformat(),
                "realized_return": realized_return,
                "direction_correct": bool(
                    (float(str(prediction["predicted_return"])) > 0) == (realized_return > 0)
                ),
                "resolved_at": current_time.isoformat(),
            }
            self._append(outcome)
            resolved.add(prediction_id)
            resolved_count += 1
            self.emitter.emit(
                "live_outcome",
                {key: value for key, value in outcome.items() if key != "kind"},
                stage="market",
                critical=True,
            )

        status = market_status
        prediction_payload: dict[str, object] | None = None
        if market_status == "market_open":
            # Yahoo's latest daily OHLC row can be an unfinished intraday bar.
            # Do not forecast from it; wait until the session has closed.
            status = "market_open"
        elif latest_date.date().isoformat() in dates:
            status = "waiting_for_next_session"
        else:
            feature_columns = [column for column in features if not column.startswith("target_")]
            feature_values = features.loc[:, feature_columns].replace([np.inf, -np.inf], np.nan)
            target = (
                "target_class" if self.config.model.task == "classification" else "target_return"
            )
            known = (
                features["target_return"].notna()
                & features[target].notna()
                & feature_values.notna().all(axis=1)
            )
            train_x = feature_values.loc[known].astype(float)
            train_y = pd.to_numeric(features.loc[known, target], errors="coerce").astype(float)
            live_x = feature_values.loc[[latest_date]].astype(float)
            if live_x.isna().any(axis=None):
                status = "insufficient_history"
            else:
                new_labels = (
                    len(train_x)
                    if self._trained_through is None
                    else int((train_x.index > self._trained_through).sum())
                )
                retrain_due = self._model is None or new_labels >= self.retrain_sessions
                model: BaseModel | None = self._model
                if retrain_due and len(train_x) <= self.config.validation.initial_train_size:
                    status = "insufficient_history"
                else:
                    if retrain_due:
                        # Reuse chronological walk-forward folds for scheduled retrain diagnostics.
                        bounded = min(
                            len(train_x),
                            max(
                                756,
                                self.config.validation.initial_train_size
                                + self.config.validation.embargo
                                + 21,
                            ),
                        )
                        check_x, check_y = train_x.tail(bounded), train_y.tail(bounded)
                        check_returns = features.loc[check_x.index, "target_return"].astype(float)
                        initial = min(
                            self.config.validation.initial_train_size,
                            max(100, len(check_x) - 42),
                        )
                        if len(check_x) > initial + self.config.validation.embargo:
                            live_validation = self.config.validation.model_copy(
                                update={"initial_train_size": initial, "tune": False}
                            )
                            diagnostic = walk_forward_predict(
                                check_x,
                                check_y,
                                check_returns,
                                self.config.model,
                                live_validation,
                                ticker=f"live:{self.ticker}",
                                events=self.emitter,
                                cancel_event=self._stop,
                            )
                            self._append(
                                {
                                    "kind": "diagnostic",
                                    "ticker": self.ticker,
                                    "asof": current_time.isoformat(),
                                    "folds": _json_safe(diagnostic.fold_metrics),
                                }
                            )
                        model = make_model(
                            self.config.model,
                            events=self.emitter,
                            ticker=f"live:{self.ticker}",
                            cancel_event=self._stop,
                        )
                        model.fit(train_x, train_y)
                        self._model = model
                        self._trained_through = train_x.index.max()
                        version_string = json.dumps(
                            {
                                "model": self.config.model.model_dump(mode="json"),
                                "training_end": self._trained_through.isoformat(),
                                "git": git_revision(),
                            },
                            sort_keys=True,
                            default=str,
                        )
                        self._model_version = hashlib.sha256(version_string.encode()).hexdigest()[
                            :16
                        ]
                    if model is not None:
                        context = train_x.tail(max(1, self.config.model.lstm_window - 1))
                        predicted = float(np.asarray(model.predict(live_x, context)).reshape(-1)[0])
                        probability: float | None = None
                        if self.config.model.task == "classification":
                            classes = np.asarray(model.classes_)
                            up = np.flatnonzero(classes == 1)
                            probability = (
                                float(model.predict_proba(live_x, context)[0, int(up[0])])
                                if len(up)
                                else None
                            )
                            predicted = (
                                2 * probability - 1 if probability is not None else predicted
                            )
                        position = prediction_to_position(
                            pd.Series([predicted], index=live_x.index),
                            rule=self.config.backtest.signal,
                            threshold=self.config.backtest.threshold,
                            probabilities_up=(
                                pd.Series([probability], index=live_x.index)
                                if probability is not None
                                else None
                            ),
                            daily_volatility=features.loc[live_x.index, "vol_20"],
                            target_annual_volatility=self.config.backtest.target_annual_volatility,
                            leverage_cap=self.config.backtest.leverage_cap,
                        ).iloc[0]
                        prediction_id = uuid.uuid4().hex
                        prediction_payload = {
                            "prediction_id": prediction_id,
                            "ticker": self.ticker,
                            "timestamp": latest_date.date().isoformat(),
                            "predicted_return": predicted,
                            "probability_up": probability,
                            "position": float(position),
                            "model_version": self._model_version,
                            "status": "pending_outcome",
                            "generated_at": current_time.isoformat(),
                        }
                        self._append({"kind": "prediction", **prediction_payload})
                        self.emitter.emit(
                            "live_prediction", prediction_payload, stage="market", critical=True
                        )
                        status = "forecast_recorded"
        updates = {
            "status": status,
            "last_price": latest_close,
            "last_update": current_time.isoformat(),
            "data_session": latest_date.date().isoformat(),
            "stale_seconds": max(
                0.0,
                (current_time - latest_date.to_pydatetime().replace(tzinfo=UTC)).total_seconds(),
            ),
            "market_status": market_status,
            "latest_prediction": prediction_payload
            or next(
                (
                    prediction
                    for prediction in reversed(historical_predictions)
                    if isinstance(prediction.get("timestamp"), str)
                    and str(prediction["timestamp"])[:10] == latest_date.date().isoformat()
                ),
                None,
            ),
            "forward_observations": len(resolved),
            "outcomes_resolved_this_poll": resolved_count,
            "error": None,
        }
        self._set(**updates)
        return self.state()

    def _market_status(self, now: datetime) -> str:
        """Use the NYSE session schedule; a daily bar remains stale until it closes."""
        try:
            import pandas_market_calendars as calendars

            market_date = now.astimezone(ZoneInfo("America/New_York")).date().isoformat()
            schedule = calendars.get_calendar("NYSE").schedule(
                start_date=market_date, end_date=market_date
            )
            if schedule.empty:
                return "market_closed"
            market_open = schedule.iloc[0]["market_open"].to_pydatetime()
            market_close = schedule.iloc[0]["market_close"].to_pydatetime()
            return "market_open" if market_open <= now < market_close else "market_closed"
        except (ImportError, ValueError, IndexError):
            return "market_status_unknown"


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
