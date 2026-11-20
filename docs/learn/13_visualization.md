# Live visualization

### Versioned event schema
**One-line definition:** An event is a timestamped fact emitted by the pipeline and described by a versioned data contract.
**Why it matters here:** The UI must render actual data and know whether fields are compatible when reconnecting to an older run.
**How it works:** Each envelope carries schema version, event type, timestamp, run ID, stage, payload, and sequence. Known v1 events validate through Pydantic. Unknown future versions and names are skipped during replay; existing payloads can gain optional keys without changing the envelope.
**Tiny example:** The event-contract test parses an older stage-progress envelope that lacks stage and payload, applying their defaults of `pipeline` and an empty mapping.
**In our code:** `src/srp/events/schema.py::EventEnvelope`
**Common mistake:** Rendering an unknown event as if its fields had known meaning.
**Quick check:** What does replay do with a schema version it cannot understand?
It skips that event rather than guessing.

### Bounded event bus and drop policy
**One-line definition:** The event bus sends observations through a bounded queue to background subscribers.
**Why it matters here:** Visualization must not alter calculations or allow a slow browser to grow memory without limit.
**How it works:** With no subscriber, `EventEmitter` returns before creating a Pydantic object. When the queue fills, low-priority samples can be dropped and counted; stage boundaries, fold results, metrics, and errors use critical delivery and wait for capacity.
**Tiny example:** The backpressure test fills a one-slot queue, drops 1 resource sample, then releases the worker and confirms the critical stage-finished event arrives.
**In our code:** `src/srp/events/bus.py::EventBus.publish`
**Common mistake:** Dropping every event uniformly, which can leave a replay with a started stage but no result or failure.
**Quick check:** Can resource samples be dropped when the bus is full?
Yes. Critical research results cannot.

### Recording and replay
**One-line definition:** Recording writes events as JSON Lines so a past run can be reconstructed without rerunning its models.
**Why it matters here:** A late dashboard connection needs current state, and a replay should show what the original pipeline actually emitted.
**How it works:** The recorder appends validated event JSON and flushes critical boundaries. Replay reads lines in order, validates each envelope, and optionally respects timestamp gaps at a chosen speed. State reduction is deterministic when reducers are pure.
**Tiny example:** The executed recorder test writes 3 events, then replay delivers the same 3 event names in the same order with sequences 1, 2, and 3.
**In our code:** `src/srp/events/replay.py::replay_events`
**Common mistake:** Replaying with generated replacement curves instead of the events saved by the real run.
**Quick check:** Does zero replay speed skip validation?
No. It only removes wall-clock waiting.

### Observer purity and overhead
**One-line definition:** An observer receives facts about computation but never feeds data back into the research calculation.
**Why it matters here:** A dashboard must not change OOS predictions, backtest returns, or Monte Carlo outcomes.
**How it works:** Event hooks are optional. Feature batches are built by the same function with or without a listener; the test compares their data frames exactly. A timed no-listener benchmark checks that instrumentation stays within the 5% budget.
**Tiny example:** The executed purity test compares both ticker feature frames cell by cell and asserts the measured no-listener overhead is at most 5%.
**In our code:** `tests/test_events.py::test_observer_purity_and_no_listener_overhead`
**Common mistake:** Letting the display callback mutate a prediction object before it reaches the backtester.
**Quick check:** Should turning events on change the numerical output?
No. Event delivery is observational only.
