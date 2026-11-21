"""Paper-market observer contracts; all market rows are injected fixtures here."""

import json

import numpy as np
import pandas as pd

from srp.config import (
    AppConfig,
    DataConfig,
    FeatureConfig,
    ModelConfig,
    ValidationConfig,
)
from srp.live.market import LiveMarketObserver
from srp.reporting.session import create_run_session


def _prices(periods: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(71)
    dates = pd.bdate_range("2024-01-02", periods=periods)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, periods)))
    open_price = close * np.exp(rng.normal(0, 0.001, periods))
    frame = pd.DataFrame(
        {
            "Open": open_price,
            "High": np.maximum(open_price, close) * 1.004,
            "Low": np.minimum(open_price, close) * 0.996,
            "Close": close,
            "Volume": rng.integers(100_000, 500_000, periods),
        },
        index=dates,
    )
    vix = frame.copy()
    volatility_index = 18 + np.linspace(0, 8, periods)
    vix.loc[:, "Open"] = volatility_index
    vix.loc[:, "High"] = volatility_index + 0.2
    vix.loc[:, "Low"] = volatility_index - 0.2
    vix.loc[:, "Close"] = volatility_index
    return {"SPY": frame, "^VIX": vix}


def test_paper_observer_waits_for_close_then_appends_next_session_outcome(
    tmp_path, monkeypatch
) -> None:
    config = AppConfig(
        data=DataConfig(
            tickers=["SPY", "^VIX"],
            benchmark="SPY",
            vix_ticker="^VIX",
            start_date="2024-01-02",
            min_history=300,
        ),
        features=FeatureConfig(return_lags=5, warmup=60),
        validation=ValidationConfig(
            initial_train_size=100, test_size=20, refit_frequency=20, embargo=1
        ),
        model=ModelConfig(name="zero"),
        output_dir=tmp_path / "runs",
    )
    available = {"prices": _prices(360)}
    session = create_run_session(config.output_dir, run_id="paper-observer")
    ledger = session.run_dir / "forward_ledger.jsonl"
    observer = LiveMarketObserver(
        config,
        "SPY",
        ledger,
        session.emitter,
        poll_seconds=300,
        retrain_sessions=21,
        fetcher=lambda: available["prices"],
    )
    try:
        monkeypatch.setattr(observer, "_market_status", lambda now: "market_open")
        open_state = observer.poll_once()
        assert open_state["status"] == "market_open"
        assert not ledger.exists()

        monkeypatch.setattr(observer, "_market_status", lambda now: "market_closed")
        first = observer.poll_once()
        assert first["status"] == "forecast_recorded"
        assert first["paper_only"] is True
        assert observer.poll_once()["status"] == "waiting_for_next_session"
        initial_lines = ledger.read_text(encoding="utf-8").splitlines()
        assert sum(json.loads(line).get("kind") == "prediction" for line in initial_lines) == 1

        available["prices"] = _prices(361)
        open_date = pd.Timestamp(available["prices"]["SPY"].index[-1])
        open_time = open_date.tz_localize("America/New_York").replace(hour=15).to_pydatetime()
        monkeypatch.setattr(observer, "_market_status", lambda now: "market_open")
        open_state = observer.poll_once(now=open_time)
        open_lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        assert open_state["status"] == "market_open"
        assert sum(row.get("kind") == "outcome" for row in open_lines) == 0
        assert sum(row.get("kind") == "prediction" for row in open_lines) == 1

        closed_time = open_date.tz_localize("America/New_York").replace(hour=17).to_pydatetime()
        monkeypatch.setattr(observer, "_market_status", lambda now: "market_closed")
        second = observer.poll_once(now=closed_time)
        lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        forecasts = [row for row in lines if row.get("kind") == "prediction"]
        outcomes = [row for row in lines if row.get("kind") == "outcome"]
        assert len(forecasts) == 2
        assert len(outcomes) == 1
        assert outcomes[0]["prediction_id"] == forecasts[0]["prediction_id"]
        assert outcomes[0]["outcome_timestamp"] == forecasts[1]["timestamp"]
        assert len(initial_lines) < len(lines)
        assert second["forward_observations"] == 1
        assert second["status"] == "forecast_recorded"
    finally:
        session.close()
