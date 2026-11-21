"""Local FastAPI server for live events, saved runs, artifacts, and safe cancellation.

Concept: docs/learn/13_visualization.md#snapshot-plus-delta-state
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from queue import Empty
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.stats import norm

from srp.config import AppConfig, load_config
from srp.events.replay import iter_events
from srp.live.market import LiveMarketObserver
from srp.live.resources import ResourceSampler
from srp.live.state import EventHub, RunState
from srp.pipeline import RunCancelled, execute_research
from srp.reporting.session import RunSession, create_run_session

logger = logging.getLogger(__name__)
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
TICKER_PATTERN = re.compile(r"^[A-Z0-9.^_=-]{1,30}$")


class RunStartRequest(BaseModel):
    config_path: str = "configs/default.yaml"
    output_dir: str | None = None
    skip_statistics: bool = False


class ActiveRun(BaseModel):
    run_id: str
    run_dir: str
    status: str = "queued"


class MarketStartRequest(BaseModel):
    ticker: str = "SPY"
    config_path: str = "configs/default.yaml"
    poll_seconds: int = 300
    retrain_sessions: int = 21


def _validate_run_id(run_id: str) -> None:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="invalid run identifier")


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert numeric time series to JSON-safe records while preserving timestamps."""
    copy = frame.copy()
    index_name_conflicts = set(copy.index.names).intersection(copy.columns)
    if "date" in copy.columns or index_name_conflicts:
        clean = copy.reset_index(drop=True)
        date_column = "date" if "date" in clean else None
    elif isinstance(copy.index, pd.MultiIndex):
        names = list(copy.index.names)
        names[-1] = names[-1] or "date"
        copy.index.names = names
        clean = copy.astype(object).where(pd.notna(copy), None).reset_index()
        date_column = str(copy.index.names[-1])
    else:
        copy.index.name = "date"
        clean = copy.astype(object).where(pd.notna(copy), None).reset_index()
        date_column = "date"
    clean = clean.astype(object).where(pd.notna(clean), None)
    if date_column is not None:
        clean[date_column] = pd.to_datetime(clean[date_column], errors="coerce").astype(str)
    return clean.to_dict(orient="records")


def _ticker_slug(ticker: str) -> tuple[str, str]:
    symbol = ticker.upper()
    if not TICKER_PATTERN.fullmatch(symbol):
        raise HTTPException(status_code=400, detail="invalid ticker symbol")
    return symbol, symbol.replace("^", "")


def _sample_frame(frame: pd.DataFrame, points: int) -> pd.DataFrame:
    if len(frame) <= points:
        return frame
    positions = np.linspace(0, len(frame) - 1, num=points, dtype=int)
    return frame.iloc[positions]


def create_live_app(
    run_root: str | Path = "runs",
    *,
    web_dist: str | Path = "web/dist",
    max_workers: int = 2,
) -> FastAPI:
    """Construct the loopback dashboard API and static frontend host."""
    root = Path(run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    distribution = Path(web_dist).resolve()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield
        for session, future, sampler in application.state.active_runs.values():
            if not future.done():
                session.cancel_event.set()
            sampler.stop()
        observer = getattr(application.state, "market_observer", None)
        if observer is not None:
            observer.stop()
            market_thread = getattr(application.state, "market_thread", None)
            if market_thread is not None:
                market_thread.join(timeout=10)
        application.state.executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Stock Return Predictor Live Lab", version="1.0", lifespan=lifespan)
    app.state.run_root = root
    app.state.web_dist = distribution
    app.state.hub = EventHub(client_queue_size=10_000)
    app.state.active_runs = {}
    app.state.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="srp-run")
    app.state.market_state = {"enabled": False, "status": "stopped"}
    app.state.market_observer = None
    app.state.market_session = None
    app.state.market_thread = None

    def find_run(run_id: str) -> Path:
        _validate_run_id(run_id)
        for directory in root.iterdir():
            if not directory.is_dir():
                continue
            summary = _read_json(directory / "summary.json", {}) or {}
            manifest = _read_json(directory / "manifest.json", {}) or {}
            if summary.get("run_id") == run_id or manifest.get("run_id") == run_id:
                return directory
            if directory.name.endswith(f"_{run_id}"):
                return directory
        active = app.state.active_runs.get(run_id)
        if active is not None:
            return active[0].run_dir
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")

    def state_for(run_id: str, directory: Path | None = None) -> dict[str, object]:
        live_state = app.state.hub.snapshot(run_id)
        if live_state.get("sequence", 0):
            return live_state
        run_directory = directory or find_run(run_id)
        state = RunState(run_id)
        event_offset = 0
        snapshots = sorted((run_directory / "snapshots").glob("state_*.json"), reverse=True)
        for snapshot_path in snapshots:
            snapshot = _read_json(snapshot_path)
            if not isinstance(snapshot, dict) or snapshot.get("run_id") != run_id:
                continue
            try:
                state = RunState.from_dict(snapshot)
            except ValueError:
                continue
            offset = snapshot.get("_event_log_offset", 0)
            if isinstance(offset, int) and offset >= 0:
                event_offset = offset
            break
        events = run_directory / "events.jsonl"
        if events.is_file():
            for event in iter_events(events, start_offset=event_offset):
                if (event.sequence or 0) > state.sequence:
                    state.apply(event)
        return state.as_dict()

    def run_worker(config: AppConfig, skip_statistics: bool, session: RunSession) -> None:
        sampler = app.state.active_runs[session.run_id][2]
        sampler.start()
        try:
            execute_research(config, session, run_statistics=not skip_statistics)
        except RunCancelled:
            logger.info("Run %s was cancelled at a safe model/fold boundary", session.run_id)
        except Exception:
            logger.exception("Live Lab run %s failed", session.run_id)
        finally:
            sampler.stop()
            try:
                session.close()
            except Exception:
                logger.exception("Could not close run resources for %s", session.run_id)

    @app.get("/api/health")
    def health() -> dict[str, object]:
        active = sum(not future.done() for _, future, _ in app.state.active_runs.values())
        return {"status": "ok", "active_runs": active, "run_root": str(root)}

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for directory in sorted(root.iterdir(), reverse=True):
            if not directory.is_dir():
                continue
            summary = _read_json(directory / "summary.json", {}) or {}
            manifest = _read_json(directory / "manifest.json", {}) or {}
            run_id = summary.get("run_id") or manifest.get("run_id")
            if not run_id:
                continue
            state = state_for(str(run_id), directory)
            found.append(
                {
                    "run_id": run_id,
                    "directory": directory.name,
                    "created_at": summary.get("created_at_utc", manifest.get("created_at_utc")),
                    "status": state.get("status", "finished" if summary else "unknown"),
                    "model": summary.get("model"),
                    "tickers": summary.get("tickers", []),
                }
            )
        return found

    @app.post("/api/runs/start", status_code=202)
    def start_run(request: RunStartRequest) -> ActiveRun:
        config_path = Path(request.config_path).resolve()
        if not config_path.is_file():
            raise HTTPException(status_code=404, detail="configuration file does not exist")
        try:
            config = load_config(config_path)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if request.output_dir:
            config = config.model_copy(update={"output_dir": Path(request.output_dir)})
        session = create_run_session(config.output_dir, hub=app.state.hub)
        sampler = ResourceSampler(session.emitter)
        placeholder: Future[Any] = Future()
        app.state.active_runs[session.run_id] = (session, placeholder, sampler)
        future = app.state.executor.submit(run_worker, config, request.skip_statistics, session)
        app.state.active_runs[session.run_id] = (session, future, sampler)
        return ActiveRun(run_id=session.run_id, run_dir=str(session.run_dir))

    @app.post("/api/runs/{run_id}/cancel", status_code=202)
    def cancel_run(run_id: str) -> dict[str, str]:
        _validate_run_id(run_id)
        active = app.state.active_runs.get(run_id)
        if active is None or active[1].done():
            raise HTTPException(status_code=409, detail="run is not active")
        active[0].cancel_event.set()
        return {"run_id": run_id, "status": "cancellation_requested"}

    @app.get("/api/runs/{run_id}/state")
    def get_state(run_id: str) -> dict[str, object]:
        return state_for(run_id, find_run(run_id))

    @app.get("/api/runs/{run_id}/events")
    def get_events(
        run_id: str,
        after_sequence: int = Query(default=0, ge=0),
        limit: int = Query(default=2_000, ge=1, le=10_000),
    ) -> list[dict[str, Any]]:
        event_file = find_run(run_id) / "events.jsonl"
        if not event_file.is_file():
            return []
        matching = [
            event.model_dump(mode="json")
            for event in iter_events(event_file)
            if (event.sequence or 0) > after_sequence
        ]
        return matching[-limit:]

    @app.get("/api/runs/{run_id}/prices")
    def get_prices(
        run_id: str, ticker: str, points: int = Query(default=2_000, ge=50, le=10_000)
    ) -> dict[str, Any]:
        symbol, slug = _ticker_slug(ticker)
        path = find_run(run_id) / "prices" / f"{slug}.parquet"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="price artifact not found")
        frame = pd.read_parquet(path)
        frame = _sample_frame(frame, points)
        return {"ticker": symbol, "columns": list(frame.columns), "rows": _records(frame)}

    @app.get("/api/runs/{run_id}/features")
    def get_features(
        run_id: str,
        ticker: str,
        feature: str | None = None,
        points: int = Query(default=2_000, ge=50, le=10_000),
    ) -> dict[str, Any]:
        symbol, slug = _ticker_slug(ticker)
        path = find_run(run_id) / "features" / f"{slug}.parquet"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="feature artifact not found")
        frame = pd.read_parquet(path)
        feature_columns = [column for column in frame if not column.startswith("target_")]
        if feature is not None and feature not in feature_columns:
            raise HTTPException(status_code=404, detail="feature name not found")
        columns = [feature] if feature else feature_columns
        view = frame.loc[:, columns + (["target_return"] if "target_return" in frame else [])]
        view = _sample_frame(view, points)
        return {"ticker": symbol, "features": feature_columns, "rows": _records(view)}

    @app.get("/api/runs/{run_id}/predictions")
    def get_predictions(
        run_id: str,
        ticker: str | None = None,
        points: int = Query(default=5_000, ge=50, le=20_000),
    ) -> dict[str, Any]:
        path = find_run(run_id) / "predictions.parquet"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="prediction artifact not found")
        frame = pd.read_parquet(path)
        if ticker:
            symbol, _ = _ticker_slug(ticker)
            try:
                frame = frame.xs(symbol, level="ticker")
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="ticker prediction not found") from exc
        frame = _sample_frame(frame, points)
        return {"rows": _records(frame)}

    @app.get("/api/runs/{run_id}/backtest")
    def get_backtest(
        run_id: str,
        ticker: str = "portfolio",
        points: int = Query(default=5_000, ge=50, le=20_000),
    ) -> dict[str, Any]:
        if ticker == "portfolio":
            filename = "portfolio_daily.parquet"
        else:
            _, slug = _ticker_slug(ticker)
            filename = f"backtests/{slug}_daily.parquet"
        path = find_run(run_id) / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="backtest artifact not found")
        frame = pd.read_parquet(path)
        frame = _sample_frame(frame, points)
        return {"rows": _records(frame)}

    @app.get("/api/runs/{run_id}/monte-carlo")
    def get_monte_carlo(
        run_id: str, points: int = Query(default=1_000, ge=50, le=5_000)
    ) -> dict[str, Any]:
        directory = find_run(run_id)
        fan_path = directory / "monte_carlo" / "wealth_fan.parquet"
        lengths_path = directory / "monte_carlo" / "block_lengths.json"
        if not fan_path.is_file():
            raise HTTPException(
                status_code=404, detail="Monte Carlo statistics are not available for this run"
            )
        frame = pd.read_parquet(fan_path)
        frame = _sample_frame(frame, points)
        lengths = _read_json(lengths_path, {}) or {}
        return {
            "rows": _records(frame),
            "method": "stationary and circular block bootstrap",
            "paths": _read_json(directory / "summary.json", {}).get("bootstrap_paths"),
            "block_length": lengths,
        }

    @app.get("/api/runs/{run_id}/sensitivity")
    def get_sensitivity(run_id: str) -> dict[str, Any]:
        path = find_run(run_id) / "monte_carlo" / "sensitivity.csv"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="sensitivity analysis is not available")
        frame = pd.read_csv(path).astype(object)
        frame = frame.where(pd.notna(frame), None)
        return {"rows": frame.to_dict(orient="records")}

    @app.get("/api/runs/{run_id}/model-race")
    def get_model_race(run_id: str) -> dict[str, Any]:
        path = find_run(run_id) / "model_race.csv"
        if not path.is_file():
            return {
                "rows": [],
                "unavailable": _read_json(find_run(run_id) / "model_race_unavailable.json", {}),
            }
        frame = pd.read_csv(path, parse_dates=["date"])
        return {"rows": _records(frame)}

    @app.get("/api/runs/{run_id}/analysis")
    def get_analysis(run_id: str, ticker: str) -> dict[str, Any]:
        symbol, slug = _ticker_slug(ticker)
        directory = find_run(run_id)
        path = directory / "prices" / f"{slug}.parquet"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="price artifact not found")
        frame = pd.read_parquet(path)
        close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        returns = close.pct_change().dropna()
        try:
            from statsmodels.tsa.stattools import adfuller

            adf = adfuller(
                close.to_numpy(dtype=float), regression="c", autolag="AIC", result_object=False
            )
            adf_return = adfuller(
                returns.to_numpy(dtype=float), regression="c", autolag="AIC", result_object=False
            )
            adf_result: dict[str, Any] = {
                "statistic": float(adf[0]),
                "p_value": float(adf[1]),
                "lags": int(adf[2]),
                "observations": int(adf[3]),
                "return_statistic": float(adf_return[0]),
                "return_p_value": float(adf_return[1]),
            }
        except ImportError:
            adf_result = {"available": False, "reason": "statsmodels is not installed"}
        rolling = returns.rolling(21).std(ddof=1) * np.sqrt(252)
        normal_x = np.linspace(float(returns.quantile(0.001)), float(returns.quantile(0.999)), 101)
        mean, std = float(returns.mean()), float(returns.std(ddof=1))
        empirical = returns.quantile(np.linspace(0.01, 0.99, 99)).to_numpy()
        theoretical = norm.ppf(np.linspace(0.01, 0.99, 99), loc=mean, scale=std)
        quality = _read_json(directory / "data_quality.json", {}) or {}
        quality_issues = quality.get("issues", []) if isinstance(quality, dict) else []
        correlations: dict[str, float | None] = {}
        for candidate in sorted((directory / "prices").glob("*.parquet")):
            if candidate.stem == slug:
                continue
            other = pd.read_parquet(candidate)
            if "Close" not in other:
                continue
            aligned = pd.concat(
                [returns.rename(symbol), other["Close"].pct_change().rename(candidate.stem)], axis=1
            ).dropna()
            correlations[candidate.stem] = (
                float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])) if len(aligned) > 2 else None
            )
        return {
            "ticker": symbol,
            "adf": adf_result,
            "return_mean": mean,
            "return_std": std,
            "return_skew": float(returns.skew()),
            "return_excess_kurtosis": float(returns.kurt()),
            "return_histogram": {
                "edges": np.histogram_bin_edges(returns, bins="fd").tolist(),
                "counts": np.histogram(returns, bins="fd")[0].tolist(),
                "normal_x": normal_x.tolist(),
                "normal_density": (
                    norm.pdf(normal_x, loc=mean, scale=std)
                    * len(returns)
                    * np.diff(np.histogram_bin_edges(returns, bins="fd")).mean()
                ).tolist(),
            },
            "qq": {"normal": theoretical.tolist(), "empirical": empirical.tolist()},
            "rolling_volatility": _records(rolling.to_frame("volatility")),
            "return_correlation": correlations,
            "quality_issue_count": len(quality_issues),
            "observations": len(frame),
        }

    @app.get("/api/runs/{run_id}/feature-importance")
    def get_feature_importance(
        run_id: str, ticker: str | None = None, limit: int = Query(default=30, ge=1, le=100)
    ) -> dict[str, Any]:
        path = find_run(run_id) / "permutation_importance.csv"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="feature-importance artifact not found")
        frame = pd.read_csv(path)
        if ticker is not None and "ticker" in frame:
            frame = frame.loc[frame["ticker"] == ticker.upper()]
        value_columns = [column for column in frame if column not in {"ticker", "feature"}]
        if "feature" not in frame or not value_columns:
            raise HTTPException(
                status_code=422, detail="feature-importance artifact has an unknown layout"
            )
        value_column = value_columns[0]
        frame = frame.sort_values(value_column, ascending=False).head(limit)
        return {
            "rows": frame.loc[:, ["feature", value_column]]
            .rename(columns={value_column: "importance"})
            .to_dict(orient="records"),
            "source": "permutation_importance.csv",
        }

    @app.get("/api/learn/{note}")
    def get_learning_note(note: str) -> FileResponse:
        if not re.fullmatch(r"(?:0[0-9]|1[0-3])_[a-z0-9_]+", note):
            raise HTTPException(status_code=400, detail="invalid note identifier")
        docs = Path.cwd() / "docs" / "learn"
        target = (docs / f"{note}.md").resolve()
        try:
            target.relative_to(docs.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="note path escapes learning notes") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="learning note not found")
        return FileResponse(target, media_type="text/plain; charset=utf-8")

    @app.get("/api/runs/{run_id}/artifacts/{artifact:path}")
    def get_artifact(run_id: str, artifact: str) -> FileResponse:
        directory = find_run(run_id)
        target = (directory / artifact).resolve()
        try:
            target.relative_to(directory.resolve())
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="artifact path escapes run directory"
            ) from exc
        allowed = {".csv", ".json", ".parquet", ".html", ".md"}
        if not target.is_file() or target.suffix.lower() not in allowed:
            raise HTTPException(status_code=404, detail="artifact not found")
        return FileResponse(target)

    @app.websocket("/ws/events")
    async def websocket_events(websocket: WebSocket, run_id: str) -> None:
        _validate_run_id(run_id)
        try:
            directory = find_run(run_id)
        except HTTPException:
            directory = None
        await websocket.accept()
        channel, snapshot = app.state.hub.subscribe_snapshot(run_id)
        if snapshot.get("sequence", 0) == 0 and directory is not None:
            snapshot = state_for(run_id, directory)
        await websocket.send_json({"kind": "snapshot", "state": snapshot})
        try:
            while True:
                try:
                    event = await asyncio.to_thread(channel.get, True, 15)
                except Empty:
                    await websocket.send_json({"kind": "heartbeat"})
                    continue
                await websocket.send_json({"kind": "event", "event": event.model_dump(mode="json")})
        except WebSocketDisconnect:
            logger.debug("Dashboard client disconnected from run %s", run_id)
        finally:
            app.state.hub.unsubscribe(run_id, channel)

    @app.get("/sse/events")
    async def sse_events(run_id: str) -> StreamingResponse:
        _validate_run_id(run_id)
        try:
            directory = find_run(run_id)
        except HTTPException:
            directory = None
        channel, snapshot = app.state.hub.subscribe_snapshot(run_id)
        if snapshot.get("sequence", 0) == 0 and directory is not None:
            snapshot = state_for(run_id, directory)

        async def stream():
            try:
                yield f"event: snapshot\ndata: {json.dumps(snapshot, default=str)}\n\n"
                while True:
                    try:
                        event = await asyncio.to_thread(channel.get, True, 15)
                    except Empty:
                        yield ": keepalive\n\n"
                        continue
                    yield (
                        f"id: {event.sequence or 0}\nevent: {event.type.value}\n"
                        f"data: {event.model_dump_json()}\n\n"
                    )
            finally:
                app.state.hub.unsubscribe(run_id, channel)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/market/state")
    def market_state() -> dict[str, object]:
        observer = app.state.market_observer
        return observer.state() if observer is not None else app.state.market_state

    @app.post("/api/market/start", status_code=202)
    def start_market(request: MarketStartRequest) -> dict[str, object]:
        if request.poll_seconds < 300:
            raise HTTPException(
                status_code=422,
                detail="market polling is limited to once every 300 seconds or slower",
            )
        if request.retrain_sessions < 1 or request.retrain_sessions > 252:
            raise HTTPException(
                status_code=422, detail="retrain cadence must be between 1 and 252 sessions"
            )
        current = app.state.market_observer
        if current is not None and current.state().get("enabled"):
            raise HTTPException(status_code=409, detail="market observer is already running")
        config_path = Path(request.config_path).resolve()
        if not config_path.is_file():
            raise HTTPException(status_code=404, detail="configuration file does not exist")
        try:
            config = load_config(config_path)
            ticker = request.ticker.upper()
            _ticker_slug(ticker)
            if ticker not in config.data.tickers or ticker == config.data.vix_ticker:
                raise ValueError("live ticker must be a configured predictive asset")
            session = create_run_session(root, hub=app.state.hub)
            ledger_path = session.run_dir / "forward_ledger.jsonl"
            observer = LiveMarketObserver(
                config,
                ticker,
                ledger_path,
                session.emitter,
                poll_seconds=request.poll_seconds,
                retrain_sessions=request.retrain_sessions,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        def market_worker() -> None:
            try:
                observer.run_forever()
            finally:
                try:
                    session.close({"run_id": session.run_id, "market": observer.state()})
                except Exception:
                    logger.exception("Could not close live market session")

        app.state.market_observer = observer
        app.state.market_session = session
        app.state.market_thread = threading.Thread(
            target=market_worker, name="srp-market", daemon=True
        )
        app.state.market_thread.start()
        return {
            "run_id": session.run_id,
            "status": "starting",
            "ticker": ticker,
            "poll_seconds": request.poll_seconds,
            "retrain_sessions": request.retrain_sessions,
            "paper_only": True,
        }

    @app.post("/api/market/stop", status_code=202)
    def stop_market() -> dict[str, str]:
        observer = app.state.market_observer
        if observer is None or not observer.state().get("enabled"):
            raise HTTPException(status_code=409, detail="market observer is not running")
        observer.stop()
        return {"status": "stopping"}

    @app.get("/api/market/ledger")
    def market_ledger(
        limit: int = Query(default=1_000, ge=1, le=10_000),
    ) -> list[dict[str, object]]:
        session = app.state.market_session
        if session is None:
            return []
        ledger = session.run_dir / "forward_ledger.jsonl"
        if not ledger.is_file():
            return []
        records: list[dict[str, object]] = []
        with ledger.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records[-limit:]

    if distribution.is_dir() and (distribution / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=distribution / "assets"), name="assets")

        @app.get("/{client_path:path}")
        def serve_frontend(client_path: str) -> FileResponse:
            requested = (distribution / client_path).resolve()
            try:
                requested.relative_to(distribution)
            except ValueError as exc:
                raise HTTPException(status_code=404) from exc
            if client_path and requested.is_file():
                return FileResponse(requested)
            return FileResponse(distribution / "index.html")

    return app
