"""Stage instrumentation helper.

Concept: docs/learn/13_visualization.md#observer-purity-and-overhead
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from srp.events.bus import EventEmitter


@contextmanager
def stage_events(
    events: EventEmitter | None,
    name: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Emit lossless stage boundaries and elapsed duration without affecting work."""
    if events is None or not events.bus.subscriber_count:
        yield
        return
    started = time.perf_counter()
    events.emit("stage_started", metadata or {}, stage=name, critical=True)
    try:
        yield
    except InterruptedError:
        elapsed = time.perf_counter() - started
        events.emit(
            "stage_finished",
            {"elapsed_seconds": elapsed, "status": "cancelled"},
            stage=name,
            critical=True,
        )
        raise
    except Exception as exc:
        events.emit(
            "run_failed",
            {"error": str(exc), "error_type": type(exc).__name__},
            stage=name,
            critical=True,
        )
        raise
    else:
        elapsed = time.perf_counter() - started
        events.emit("stage_finished", {"elapsed_seconds": elapsed}, stage=name, critical=True)
