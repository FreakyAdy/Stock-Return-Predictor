"""Append-only JSONL event persistence and materialized snapshots.

Concept: docs/learn/13_visualization.md#recording-and-replay
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from srp.events.bus import EventBus
from srp.events.schema import CRITICAL_EVENT_TYPES, EventEnvelope


class EventRecorder:
    """Write dispatched events and sequence-aligned materialized state checkpoints."""

    def __init__(
        self,
        run_dir: str | Path,
        snapshot_interval: int = 5_000,
        snapshot_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        if snapshot_interval < 1:
            raise ValueError("snapshot_interval must be positive")
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = self.run_dir / "snapshots"
        self.snapshot_dir.mkdir(exist_ok=True)
        self.event_path = self.run_dir / "events.jsonl"
        self.snapshot_interval = snapshot_interval
        self.snapshot_provider = snapshot_provider
        self._count = 0
        self._stream = self.event_path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()
        self._unsubscribe: Any = None

    def attach(self, bus: EventBus) -> None:
        """Subscribe the recorder to a bus exactly once."""
        if self._unsubscribe is not None:
            raise RuntimeError("recorder is already attached")
        self._unsubscribe = bus.subscribe(self.record)

    def record(self, event: EventEnvelope) -> None:
        """Append an event and checkpoint state at the configured interval."""
        checkpoint: Callable[[], dict[str, Any]] | None = None
        sequence = event.sequence or self._count + 1
        with self._lock:
            self._stream.write(event.model_dump_json() + "\n")
            self._count += 1
            if event.type in CRITICAL_EVENT_TYPES:
                self._stream.flush()
            if self.snapshot_provider is not None and self._count % self.snapshot_interval == 0:
                self._stream.flush()
                checkpoint = self.snapshot_provider
                sequence = event.sequence or self._count
        if checkpoint is not None:
            self.write_snapshot(checkpoint(), sequence)

    def write_snapshot(self, state: dict[str, Any], sequence: int) -> Path:
        """Atomically persist an application state snapshot at an event sequence."""
        payload = dict(state)
        with self._lock:
            if not self._stream.closed:
                self._stream.flush()
                payload["_event_log_offset"] = self._stream.tell()
        path = self.snapshot_dir / f"state_{sequence:012d}.json"
        temp_path = path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(payload, sort_keys=True, default=str), encoding="utf-8")
        temp_path.replace(path)
        return path

    @property
    def count(self) -> int:
        return self._count

    def close(self) -> None:
        """Unsubscribe and close the append-only event file."""
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        with self._lock:
            if not self._stream.closed:
                self._stream.flush()
                self._stream.close()
