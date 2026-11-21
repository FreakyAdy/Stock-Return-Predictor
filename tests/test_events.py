"""Event schema, bounded dispatch, recorder, replay, and observer-purity tests."""

import json
import threading
import time

import numpy as np
import pandas as pd
import pytest

from srp.config import FeatureConfig
from srp.events.bus import EventBus, EventEmitter
from srp.events.recorder import EventRecorder
from srp.events.replay import iter_events, replay_events
from srp.events.schema import EventEnvelope, parse_event
from srp.features.engineering import assemble_features
from srp.live.state import EventHub, RunState


def _prices(n: int = 320, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2022-01-03", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    open_price = close * np.exp(rng.normal(0, 0.003, n))
    return pd.DataFrame(
        {
            "Open": open_price,
            "High": np.maximum(open_price, close) * 1.005,
            "Low": np.minimum(open_price, close) * 0.995,
            "Close": close,
            "Volume": rng.integers(100_000, 1_000_000, n),
        },
        index=index,
    )


def _event(event_type: str, sequence: int | None = None) -> EventEnvelope:
    return EventEnvelope(
        type=event_type, run_id="unit-run", stage="test", payload={}, sequence=sequence
    )


def test_event_schema_accepts_older_optional_fields_and_ignores_future_versions() -> None:
    old = parse_event(
        {"type": "stage_progress", "run_id": "r1", "timestamp": "2025-01-01T00:00:00Z"}
    )
    assert old is not None and old.stage == "pipeline" and old.payload == {}
    assert parse_event({"type": "new_event", "schema_version": 1, "run_id": "r1"}) is None
    assert parse_event({"type": "stage_started", "schema_version": 2, "run_id": "r1"}) is None


def test_event_schema_rejects_invalid_core_fields() -> None:
    with pytest.raises(ValueError, match="invalid event envelope"):
        parse_event({"type": "run_started", "schema_version": 1, "stage": "x"})


def test_noncritical_events_drop_but_critical_events_are_delivered() -> None:
    bus = EventBus(max_queue_size=1)
    started = threading.Event()
    release = threading.Event()
    received: list[str] = []

    def slow_handler(event: EventEnvelope) -> None:
        if not started.is_set():
            started.set()
            release.wait(timeout=2)
        received.append(event.type.value)

    bus.subscribe(slow_handler)
    bus.publish(_event("resource_sample"))
    assert started.wait(timeout=1)
    assert bus.publish(_event("resource_sample"))
    assert not bus.publish(_event("resource_sample"))
    critical_done = threading.Event()

    def publish_critical() -> None:
        bus.publish(_event("stage_finished"))
        critical_done.set()

    thread = threading.Thread(target=publish_critical)
    thread.start()
    time.sleep(0.02)
    assert not critical_done.is_set()
    release.set()
    thread.join(timeout=2)
    bus.close()
    assert critical_done.is_set()
    assert bus.dropped_count == 1
    assert received.count("stage_finished") == 1


def test_recorder_replay_reconstructs_event_state(tmp_path) -> None:
    bus = EventBus(max_queue_size=16)
    hub = EventHub()
    run_id = "recorded-run"
    bus.subscribe(hub.publish)
    recorder = EventRecorder(
        tmp_path,
        snapshot_interval=2,
        snapshot_provider=lambda: hub.snapshot(run_id),
    )
    recorder.attach(bus)
    emitter = EventEmitter(bus, run_id)
    emitter.emit("run_started", {"config": "abc"})
    emitter.emit("stage_started", {"name": "features"})
    emitter.emit("stage_finished", {"elapsed_seconds": 1.2})
    bus.close()
    recorder.close()
    live_types = [event.type.value for event in iter_events(recorder.event_path)]
    replayed: list[str] = []
    count = replay_events(
        recorder.event_path, lambda event: replayed.append(event.type.value), speed=0
    )
    assert count == 3
    assert replayed == live_types == ["run_started", "stage_started", "stage_finished"]
    snapshot_path = tmp_path / "snapshots" / "state_000000000002.json"
    assert snapshot_path.is_file()
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    restored = RunState.from_dict(snapshot)
    for event in iter_events(recorder.event_path, start_offset=snapshot["_event_log_offset"]):
        restored.apply(event)
    assert restored.as_dict() == hub.snapshot(run_id)
    lines = [
        json.loads(line) for line in recorder.event_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [line["sequence"] for line in lines] == [1, 2, 3]


def test_observer_without_subscribers_does_not_create_events() -> None:
    bus = EventBus()
    emitter = EventEmitter(bus, "no-listeners")
    assert not emitter.emit("log_line", {"message": "not observed"})
    bus.close()


def test_observer_purity_and_no_listener_overhead() -> None:
    data = {"SPY": _prices(330, 1), "AAPL": _prices(330, 2), "^VIX": _prices(330, 3)}
    config = FeatureConfig(return_lags=5, warmup=60)
    plain = assemble_features(data, config)
    bus = EventBus()
    observed = assemble_features(data, config, events=EventEmitter(bus, "purity-run"))
    bus.close()
    for ticker in plain:
        pd.testing.assert_frame_equal(plain[ticker], observed[ticker])

    def elapsed(emitter: EventEmitter | None) -> float:
        start = time.perf_counter()
        for _ in range(6):
            assemble_features(data, config, events=emitter)
        return time.perf_counter() - start

    empty_bus = EventBus()
    no_subscriber_emitter = EventEmitter(empty_bus, "benchmark-run")
    baseline_samples: list[float] = []
    instrumented_samples: list[float] = []
    for _ in range(4):
        baseline_samples.append(elapsed(None))
        instrumented_samples.append(elapsed(no_subscriber_emitter))
    empty_bus.close()
    baseline = float(np.median(baseline_samples))
    instrumented = float(np.median(instrumented_samples))
    assert instrumented <= baseline * 1.05, (
        f"event instrumentation overhead was {instrumented / baseline - 1:.1%}"
    )


def test_real_feature_event_is_jsonl_serializable(tmp_path) -> None:
    data = {"SPY": _prices(320, 1), "AAPL": _prices(320, 2), "^VIX": _prices(320, 3)}
    bus = EventBus(max_queue_size=16)
    recorder = EventRecorder(tmp_path)
    recorder.attach(bus)
    assemble_features(
        data, FeatureConfig(return_lags=4, warmup=60), events=EventEmitter(bus, "feature-run")
    )
    bus.close()
    recorder.close()
    events = list(iter_events(recorder.event_path))
    feature_event = next(
        event
        for event in events
        if event.type.value == "feature_batch_computed" and event.payload["ticker"] == "AAPL"
    )
    assert feature_event.payload["ticker"] == "AAPL"
    assert len(feature_event.payload["latest_values"]) > 20


def test_event_dispatch_sustains_5000_events_per_second_with_three_consumers() -> None:
    bus = EventBus(max_queue_size=10_000)
    latencies: list[float] = []
    per_consumer = [0, 0, 0]

    def consumer(position: int):
        def receive(event: EventEnvelope) -> None:
            per_consumer[position] += 1
            latencies.append(time.perf_counter() - float(event.payload["emitted_at"]))

        return receive

    for position in range(3):
        bus.subscribe(consumer(position))
    started = time.perf_counter()
    for _ in range(5000):
        bus.publish(
            _event("resource_sample").model_copy(
                update={"payload": {"emitted_at": time.perf_counter()}}
            )
        )
    bus.close()
    elapsed = time.perf_counter() - started
    assert per_consumer == [5000, 5000, 5000]
    assert bus.dropped_count == 0
    assert elapsed < 1.0
    assert np.percentile(latencies, 95) < 0.250
