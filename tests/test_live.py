"""Typed event, state projection, and local REST/WebSocket contract tests."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from srp.config import AppConfig
from srp.events.schema import EventEnvelope, EventType, parse_event
from srp.events.typescript import check_typescript
from srp.live.server import create_live_app
from srp.live.state import EventHub, RunState
from srp.reporting.session import create_run_session, write_run_manifest


def _event(
    kind: EventType, run_id: str = "live-test", payload: dict | None = None
) -> EventEnvelope:
    return EventEnvelope(type=kind, run_id=run_id, stage="test", payload=payload or {})


def test_payloads_are_typed_and_generated_types_match_schema() -> None:
    valid = _event(
        EventType.BACKTEST_STEP,
        payload={"ticker": "AAPL", "date": "2025-01-03", "position": 1.0, "equity": 1.02},
    )
    assert valid.payload["position"] == 1.0
    with pytest.raises(ValueError, match="invalid event envelope"):
        parse_event(
            {
                "type": "backtest_step",
                "run_id": "live-test",
                "stage": "test",
                "payload": {"position": "up"},
            }
        )
    assert check_typescript()


def test_snapshot_plus_delta_hub_is_bounded_and_replayable() -> None:
    hub = EventHub(client_queue_size=1)
    hub.publish(_event(EventType.RUN_STARTED, payload={"tickers": ["SPY"]}))
    channel, snapshot = hub.subscribe_snapshot("live-test")
    assert snapshot["status"] == "running"
    hub.publish(_event(EventType.STAGE_PROGRESS, payload={"completed": 1, "total": 10}))
    first = channel.get_nowait()
    assert first.type is EventType.STAGE_PROGRESS
    for index in range(2_500):
        hub.publish(_event(EventType.RESOURCE_SAMPLE, payload={"cpu_percent": index % 100}))
    assert len(hub.snapshot("live-test")["resources"]) == 1_000
    hub.unsubscribe("live-test", channel)


def test_run_state_replay_matches_live_reduction_and_server_snapshot(tmp_path) -> None:
    run_root = tmp_path / "runs"
    session = create_run_session(run_root, run_id="server-test")
    config = AppConfig()
    write_run_manifest(session, config)
    session.emitter.emit("run_started", {"tickers": ["SPY"], "model": "ridge"}, stage="run")
    session.emitter.emit(
        "fold_started",
        {"ticker": "SPY", "fold": 1, "train_start": "2020-01-01", "test_start": "2024-01-01"},
        stage="validation",
    )
    session.emitter.emit(
        "fold_finished",
        {"ticker": "SPY", "fold": 1, "n": 20, "ic_spearman": 0.1},
        stage="validation",
    )
    session.emitter.emit(
        "run_finished",
        {"run_id": session.run_id, "portfolio_metrics": {"sharpe": 0.3}},
        stage="run",
    )
    run_dir = session.run_dir
    session.close()
    expected = session.hub.snapshot(session.run_id)
    state = RunState(session.run_id)
    from srp.events.replay import iter_events

    for event in iter_events(run_dir / "events.jsonl"):
        state.apply(event)
    assert state.as_dict() == expected
    app = create_live_app(run_root, web_dist=tmp_path / "no-web")
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        listed = client.get("/api/runs").json()
        assert listed[0]["run_id"] == "server-test"
        response = client.get("/api/runs/server-test/state")
        assert response.status_code == 200
        assert response.json()["folds"]["SPY:1"]["status"] == "finished"
        events = client.get("/api/runs/server-test/events").json()
        assert events[-1]["type"] == "run_finished"
        with client.websocket_connect("/ws/events?run_id=server-test") as websocket:
            first = websocket.receive_json()
            assert first["kind"] == "snapshot"
            assert first["state"]["status"] == "finished"
        assert (run_dir / "snapshots" / f"state_{session.recorder.count:012d}.json").is_file()
        snapshot = json.loads(
            (run_dir / "snapshots" / f"state_{session.recorder.count:012d}.json").read_text()
        )
        assert snapshot["run_id"] == session.run_id


def test_artifact_api_rejects_directory_escape(tmp_path) -> None:
    root = tmp_path / "runs"
    session = create_run_session(root, run_id="safe-id")
    write_run_manifest(session, AppConfig())
    session.close()
    app = create_live_app(root, web_dist=tmp_path / "no-web")
    with TestClient(app) as client:
        result = client.get("/api/runs/safe-id/artifacts/..%2F..%2Fpyproject.toml")
        assert result.status_code in {400, 404}


def test_analysis_api_serves_only_saved_artifacts_and_learning_notes(tmp_path) -> None:
    root = tmp_path / "runs"
    session = create_run_session(root, run_id="artifact-api")
    write_run_manifest(session, AppConfig())
    (session.run_dir / "prices").mkdir(parents=True)
    (session.run_dir / "monte_carlo").mkdir(parents=True)
    dates = pd.bdate_range("2023-01-03", periods=320)
    rng = np.random.default_rng(99)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))
    price_frame = pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 100_000,
        },
        index=dates,
    )
    price_frame.to_parquet(session.run_dir / "prices" / "SPY.parquet")
    (session.run_dir / "data_quality.json").write_text(json.dumps({"issues": []}), encoding="utf-8")
    fan = pd.DataFrame(
        {
            "p05": np.linspace(1.0, 0.9, 200),
            "p50": np.linspace(1.0, 1.2, 200),
            "p95": np.linspace(1.0, 1.5, 200),
        },
        index=dates[:200],
    )
    fan.to_parquet(session.run_dir / "monte_carlo" / "wealth_fan.parquet")
    (session.run_dir / "monte_carlo" / "block_lengths.json").write_text(
        json.dumps({"stationary": 8, "circular": 11}), encoding="utf-8"
    )
    pd.DataFrame(
        {"ticker": ["SPY", "SPY"], "feature": ["ret_lag_1", "vol_20"], "importance": [0.02, 0.01]}
    ).to_csv(session.run_dir / "permutation_importance.csv", index=False)
    pd.DataFrame(
        {
            "date": dates[:2],
            "model": ["zero", "zero"],
            "net_return": [0.0, 0.0],
            "equity_curve": [1.0, 1.0],
        }
    ).to_csv(session.run_dir / "model_race.csv", index=False)
    pd.DataFrame(
        {"refit_frequency": [21], "total_cost_bps": [5.0], "threshold": [0.001], "sharpe": [0.4]}
    ).to_csv(session.run_dir / "monte_carlo" / "sensitivity.csv", index=False)
    session.write_json("summary.json", {"run_id": session.run_id, "bootstrap_paths": 100})
    session.close()

    app = create_live_app(root, web_dist=tmp_path / "no-web")
    with TestClient(app) as client:
        assert (
            len(client.get("/api/runs/artifact-api/prices?ticker=SPY&points=100").json()["rows"])
            <= 100
        )
        analysis = client.get("/api/runs/artifact-api/analysis?ticker=SPY")
        assert analysis.status_code == 200
        assert 0 <= analysis.json()["adf"]["p_value"] <= 1
        assert analysis.json()["observations"] == 320
        assert client.get("/api/runs/artifact-api/monte-carlo").json()["paths"] == 100
        assert (
            client.get("/api/runs/artifact-api/feature-importance?ticker=SPY").json()["rows"][0][
                "feature"
            ]
            == "ret_lag_1"
        )
        assert client.get("/api/runs/artifact-api/model-race").json()["rows"][0]["model"] == "zero"
        assert client.get("/api/runs/artifact-api/sensitivity").json()["rows"][0]["sharpe"] == 0.4
        assert "Versioned event schema" in client.get("/api/learn/13_visualization").text
        assert client.post("/api/market/start", json={"poll_seconds": 5}).status_code == 422
