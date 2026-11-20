"""Bounded asynchronous event dispatcher with lossless critical delivery.

Concept: docs/learn/13_visualization.md#bounded-event-bus-and-drop-policy
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

from srp.events.schema import CRITICAL_EVENT_TYPES, EventEnvelope

logger = logging.getLogger(__name__)
EventHandler = Callable[[EventEnvelope], None]


class EventBus:
    """Dispatch events on one worker; only droppable events are discarded at capacity."""

    def __init__(self, max_queue_size: int = 10_000) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive")
        self._queue: queue.Queue[EventEnvelope | None] = queue.Queue(maxsize=max_queue_size)
        self._callbacks: tuple[EventHandler, ...] = ()
        self._callbacks_lock = threading.Lock()
        self._sequence_lock = threading.Lock()
        self._sequence = 0
        self._dropped = 0
        self._dropped_lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._closed = False

    @property
    def subscriber_count(self) -> int:
        return len(self._callbacks)

    @property
    def dropped_count(self) -> int:
        with self._dropped_lock:
            return self._dropped

    def subscribe(self, handler: EventHandler) -> Callable[[], None]:
        """Register a consumer and return an idempotent unsubscribe function."""
        if self._closed:
            raise RuntimeError("event bus is closed")
        with self._callbacks_lock:
            self._callbacks = (*self._callbacks, handler)
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._dispatch, name="srp-event-bus", daemon=True
                )
                self._worker.start()

        def unsubscribe() -> None:
            with self._callbacks_lock:
                self._callbacks = tuple(
                    callback for callback in self._callbacks if callback is not handler
                )

        return unsubscribe

    def publish(self, event: EventEnvelope, *, critical: bool | None = None) -> bool:
        """Queue an event, blocking only for critical events when backpressure occurs."""
        if self._closed:
            raise RuntimeError("event bus is closed")
        if not self._callbacks:
            return False
        with self._sequence_lock:
            self._sequence += 1
            sequenced = event.model_copy(update={"sequence": self._sequence})
        must_deliver = event.type in CRITICAL_EVENT_TYPES if critical is None else critical
        if must_deliver:
            self._queue.put(sequenced)
            return True
        try:
            self._queue.put_nowait(sequenced)
            return True
        except queue.Full:
            with self._dropped_lock:
                self._dropped += 1
            return False

    def close(self, timeout: float = 5.0) -> None:
        """Drain queued messages and stop the dispatcher."""
        if self._closed:
            return
        self._closed = True
        worker = self._worker
        if worker is not None:
            self._queue.put(None)
            worker.join(timeout=timeout)
            if worker.is_alive():
                raise TimeoutError("event bus dispatcher did not stop before timeout")

    def _dispatch(self) -> None:
        while True:
            event = self._queue.get()
            try:
                if event is None:
                    return
                for callback in self._callbacks:
                    try:
                        callback(event)
                    except Exception:
                        logger.exception("Event subscriber failed for %s", event.type.value)
            finally:
                self._queue.task_done()


class EventEmitter:
    """Convenience wrapper that cheaply no-ops when no event consumer is attached."""

    def __init__(self, bus: EventBus, run_id: str, stage: str = "pipeline") -> None:
        self.bus = bus
        self.run_id = run_id
        self.stage = stage

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        stage: str | None = None,
        critical: bool | None = None,
    ) -> bool:
        if not self.bus.subscriber_count:
            return False
        from srp.events.schema import EventEnvelope, EventType

        event = EventEnvelope(
            type=EventType(event_type),
            run_id=self.run_id,
            stage=stage or self.stage,
            payload=payload or {},
        )
        return self.bus.publish(event, critical=critical)
