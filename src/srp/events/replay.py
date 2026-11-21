"""Timestamp-aware event replay. Concept: docs/learn/13_visualization.md#recording-and-replay"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from srp.events.schema import EventEnvelope, parse_event


def iter_events(path: str | Path, *, start_offset: int = 0) -> Iterator[EventEnvelope]:
    """Read and validate event envelopes, skipping unknown forward versions safely."""
    if start_offset < 0:
        raise ValueError("event start offset must be nonnegative")
    with Path(path).open(encoding="utf-8") as stream:
        if start_offset:
            stream.seek(start_offset)
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = parse_event(json.loads(line))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"invalid event at {path}:{line_number}: {exc}") from exc
            if event is not None:
                yield event


def replay_events(
    path: str | Path,
    handler: Callable[[EventEnvelope], None],
    *,
    speed: float = 1.0,
) -> int:
    """Replay event deltas in timestamp order, returning the number delivered.

    A speed of zero delivers events immediately; 4.0 compresses wall-clock gaps to a
    quarter of their original duration.
    """
    if speed < 0:
        raise ValueError("speed must be nonnegative")
    last_timestamp = None
    count = 0
    for event in iter_events(path):
        if speed > 0 and last_timestamp is not None:
            delay = (event.timestamp - last_timestamp).total_seconds() / speed
            if delay > 0:
                time.sleep(delay)
        handler(event)
        last_timestamp = event.timestamp
        count += 1
    return count
