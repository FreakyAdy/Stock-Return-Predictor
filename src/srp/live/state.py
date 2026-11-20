"""Materialized dashboard state reduced only from real persisted pipeline events.

Concept: docs/learn/13_visualization.md#snapshot-plus-delta-state
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from queue import Full, Queue

from srp.events.schema import EventEnvelope, EventType


@dataclass
class RunState:
    """Bounded in-memory projection used for late joiners and dashboard panels."""

    run_id: str
    status: str = "pending"
    stage: str = "pipeline"
    started_at: str | None = None
    finished_at: str | None = None
    error: dict[str, object] | None = None
    config: dict[str, object] = field(default_factory=dict)
    stage_status: dict[str, dict[str, object]] = field(default_factory=dict)
    folds: dict[str, dict[str, object]] = field(default_factory=dict)
    latest_metrics: dict[str, object] = field(default_factory=dict)
    ticker_rows: dict[str, deque[dict[str, object]]] = field(default_factory=dict)
    feature_batches: dict[str, dict[str, object]] = field(default_factory=dict)
    tree_progress: dict[str, dict[str, object]] = field(default_factory=dict)
    epoch_events: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=2_000))
    backtest_rows: dict[str, deque[dict[str, object]]] = field(default_factory=dict)
    mc_progress: dict[str, object] = field(default_factory=dict)
    mc_batches: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=200))
    null_samples: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=2_000))
    sensitivity_cells: deque[dict[str, object]] = field(
        default_factory=lambda: deque(maxlen=10_000)
    )
    live_ticks: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=5_000))
    live_predictions: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=5_000))
    live_outcomes: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=5_000))
    resources: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=1_000))
    logs: deque[dict[str, object]] = field(default_factory=lambda: deque(maxlen=2_000))
    sequence: int = 0
    last_timestamp: str | None = None

    def apply(self, event: EventEnvelope) -> None:
        """Apply one event; all collections have explicit bounds or final cardinality."""
        if event.run_id != self.run_id:
            raise ValueError("cannot reduce an event from another run")
        self.sequence = max(self.sequence, event.sequence or self.sequence + 1)
        self.last_timestamp = event.timestamp.isoformat()
        payload = event.payload
        event_type = event.type
        self.stage = event.stage
        if event_type is EventType.RUN_STARTED:
            self.status = "running"
            self.started_at = event.timestamp.isoformat()
            self.config = payload
        elif event_type is EventType.RUN_FINISHED:
            self.status = str(payload.get("status", "finished"))
            self.finished_at = event.timestamp.isoformat()
            self.latest_metrics.update(payload.get("portfolio_metrics", {}))
        elif event_type is EventType.RUN_FAILED:
            self.status = "failed"
            self.finished_at = event.timestamp.isoformat()
            self.error = payload
        elif event_type is EventType.STAGE_STARTED:
            self.stage_status[event.stage] = {
                "status": "running",
                "started_at": event.timestamp.isoformat(),
                **payload,
            }
        elif event_type is EventType.STAGE_PROGRESS:
            self.stage_status.setdefault(event.stage, {"status": "running"}).update(payload)
        elif event_type is EventType.STAGE_FINISHED:
            self.stage_status.setdefault(event.stage, {}).update(
                {"status": "finished", "finished_at": event.timestamp.isoformat(), **payload}
            )
        elif event_type is EventType.LOG_LINE:
            self.logs.append(payload)
        elif event_type is EventType.RESOURCE_SAMPLE:
            self.resources.append(payload)
        elif event_type is EventType.FEATURE_BATCH_COMPUTED:
            ticker = str(payload.get("ticker", ""))
            self.feature_batches[ticker] = payload
        elif event_type is EventType.TICKER_DOWNLOADED:
            ticker = str(payload.get("ticker", ""))
            self.feature_batches.setdefault(ticker, {}).update({"data": payload})
        elif event_type is EventType.VALIDATION_ISSUE:
            self.logs.append({"level": payload.get("severity", "warning"), **payload})
        elif event_type in {EventType.FOLD_STARTED, EventType.FOLD_FINISHED}:
            key = f"{payload.get('ticker', '')}:{payload.get('fold', '')}"
            state = self.folds.setdefault(key, {})
            state.update(payload)
            state["status"] = "finished" if event_type is EventType.FOLD_FINISHED else "running"
        elif event_type is EventType.TREE_PROGRESS:
            self.tree_progress[str(payload.get("ticker", "model"))] = payload
        elif event_type in {EventType.EPOCH_END, EventType.EARLY_STOP_TRIGGERED}:
            self.epoch_events.append({"type": event_type.value, **payload})
        elif event_type is EventType.PREDICTION_BATCH:
            ticker = str(payload.get("ticker", ""))
            self.ticker_rows.setdefault(ticker, deque(maxlen=1_000)).append(payload)
        elif event_type is EventType.BACKTEST_STEP:
            ticker = str(payload.get("ticker", "portfolio"))
            self.backtest_rows.setdefault(ticker, deque(maxlen=10_000)).append(payload)
        elif event_type is EventType.METRICS_UPDATE:
            self.latest_metrics.update(payload)
        elif event_type is EventType.MC_PROGRESS:
            self.mc_progress = payload
        elif event_type is EventType.MC_PATH_BATCH:
            self.mc_batches.append(payload)
        elif event_type is EventType.NULL_SAMPLE:
            self.null_samples.append(payload)
        elif event_type is EventType.SENSITIVITY_CELL:
            self.sensitivity_cells.append(payload)
        elif event_type is EventType.LIVE_TICK:
            self.live_ticks.append(payload)
        elif event_type is EventType.LIVE_PREDICTION:
            self.live_predictions.append(payload)
        elif event_type is EventType.LIVE_OUTCOME:
            self.live_outcomes.append(payload)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-friendly snapshot copy for REST and WebSocket clients."""
        return {
            "run_id": self.run_id,
            "status": self.status,
            "stage": self.stage,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "config": self.config,
            "stage_status": self.stage_status,
            "folds": self.folds,
            "latest_metrics": self.latest_metrics,
            "ticker_rows": {key: list(value) for key, value in self.ticker_rows.items()},
            "feature_batches": self.feature_batches,
            "tree_progress": self.tree_progress,
            "epoch_events": list(self.epoch_events),
            "backtest_rows": {key: list(value) for key, value in self.backtest_rows.items()},
            "mc_progress": self.mc_progress,
            "mc_batches": list(self.mc_batches),
            "null_samples": list(self.null_samples),
            "sensitivity_cells": list(self.sensitivity_cells),
            "live_ticks": list(self.live_ticks),
            "live_predictions": list(self.live_predictions),
            "live_outcomes": list(self.live_outcomes),
            "resources": list(self.resources),
            "logs": list(self.logs),
            "sequence": self.sequence,
            "last_timestamp": self.last_timestamp,
        }


class EventHub:
    """Thread-safe state reducer and bounded broadcast queues for connected clients."""

    def __init__(self, client_queue_size: int = 10_000) -> None:
        self.client_queue_size = client_queue_size
        self._states: dict[str, RunState] = {}
        self._queues: dict[str, set[Queue[EventEnvelope]]] = {}
        self._lock = threading.RLock()

    def ensure(self, run_id: str) -> RunState:
        with self._lock:
            return self._states.setdefault(run_id, RunState(run_id))

    def publish(self, event: EventEnvelope) -> None:
        with self._lock:
            self.ensure(event.run_id).apply(event)
            queues = tuple(self._queues.get(event.run_id, ()))
        is_progress = event.type in {
            EventType.STAGE_PROGRESS,
            EventType.RESOURCE_SAMPLE,
            EventType.TREE_PROGRESS,
            EventType.BACKTEST_STEP,
            EventType.MC_PROGRESS,
            EventType.MC_PATH_BATCH,
            EventType.NULL_SAMPLE,
            EventType.LIVE_TICK,
        }
        for channel in queues:
            try:
                channel.put_nowait(event)
            except Full:
                if not is_progress:
                    channel.put(event)

    def snapshot(self, run_id: str) -> dict[str, object]:
        with self._lock:
            return self.ensure(run_id).as_dict()

    def subscribe(self, run_id: str) -> Queue[EventEnvelope]:
        channel: Queue[EventEnvelope] = Queue(maxsize=self.client_queue_size)
        with self._lock:
            self._queues.setdefault(run_id, set()).add(channel)
        return channel

    def subscribe_snapshot(self, run_id: str) -> tuple[Queue[EventEnvelope], dict[str, object]]:
        """Atomically capture state and subscribe so no delta falls between the two."""
        channel: Queue[EventEnvelope] = Queue(maxsize=self.client_queue_size)
        with self._lock:
            self._queues.setdefault(run_id, set()).add(channel)
            snapshot = self.ensure(run_id).as_dict()
        return channel, snapshot

    def unsubscribe(self, run_id: str, channel: Queue[EventEnvelope]) -> None:
        with self._lock:
            self._queues.get(run_id, set()).discard(channel)
