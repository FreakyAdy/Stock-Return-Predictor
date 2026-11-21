# Live visualization

## Using the Live Lab

1. Choose a **finished run** in the top selector. The first finished run is selected by default. Use **Compare runs** to place two saved runs side by side.
2. Choose a ticker and chart type in **Data Explorer**. The global **Time range** filters linked charts. The chart toolbar supports hover, zoom, pan, and image export.
3. Select a fold to inspect its test window. Use **Replay events** to animate the recorded run log; replay does not fit models or change artifacts.
4. **Run experiment** starts a new configured research run. **Start paper observer** in Live Market starts daily forecast tracking; it does not place orders. Layout changes save in this browser and can be exported.

### Is the displayed data real?

Historical prices are adjusted daily bars retrieved from Yahoo Finance and stored with the selected run. `^VIX` is context data, not a tradable portfolio asset. Features, predictions, forecasts, and backtest returns are calculations based on those inputs. Bootstrap paths are resampled historical scenarios, not real trades or future observations. Live Market uses the daily Yahoo Finance feed; until the observer records forecasts and resolved outcomes, its fields correctly show dashes.

The **2,000 sampled observations** label means the chart API limits/downsamples displayed points for browser performance. It does not change the full-resolution data used to fit models or calculate saved metrics.

### Panel and term guide

| Panel | What it shows; key terms |
|---|---|
| Control Room | Run progress, completed **stages**, and **event sequence** (the ordered count of recorded updates). |
| Data Explorer | Adjusted **OHLC** = open, high, low, close; volume is **V** in OHLCV. **Log return** is the logarithm of a price ratio. ADF tests whether a series behaves like it has a unit root; it is not a trade signal. |
| Feature Lab | **Features** are inputs known at prediction time. **OOS** means out of sample, dates withheld from that model fit. **IC** is the rank correlation between a feature/forecast and later returns. |
| Walk-forward | **Folds** are chronological train/test windows. Each button selects a held-out test window; fold IC summarizes forecast ranking within that window. |
| Training Monitor | Random Forest shows trees built; neural models can show **epoch** (one pass through training data), training loss, and validation loss. Dashes mean that metric was not emitted by the selected model. |
| Prediction Quality | Held-out predictions against realized returns. **RMSE** is typical forecast error size; direction accuracy is the share of signs that match. Neither alone proves profitability. |
| Backtest Replay | Simulated **equity curve** compared with the benchmark. **Net of costs** includes configured commission/slippage. The slider and Replay button control display playback only. |
| Monte Carlo Theater | **Bootstrap paths** resample historical return blocks to show uncertainty. **Block length** is the estimated number of consecutive sessions per sampled block; S and C label stationary and circular methods. These are not future-price forecasts. |
| Inference & Sensitivity | **PSR** estimates the probability the Sharpe exceeds a chosen threshold; **DSR** adjusts for strategy trials; **MTRL** estimates a required evidence length. Heatmap cells show Sharpe under different cost, signal-threshold, and refit assumptions. |
| Model Race | Compares candidate models on aligned out-of-sample dates. **CAGR** is compound annual growth; **Sharpe** is excess return per unit of volatility; **drawdown** is decline from a previous equity high. |
| Live Market | Daily paper forecast, **P(up)** (estimated probability of a positive return), and **forward hit rate** (correct directions among outcomes already resolved). No broker connection or order submission exists. |

### Reading the results

Historical backtests and out-of-sample metrics describe the saved sample, not a guarantee of future performance. **Alpha** is benchmark-relative return; **beta** is sensitivity to benchmark movement. A good historical score can still be noise, so check the baselines, bootstrap intervals, permutation tests, DSR, and cost sensitivity together.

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

### Snapshot plus delta synchronization
**One-line definition:** A snapshot is the latest materialized run state; deltas are the ordered events needed to advance it.
**Why it matters here:** A browser may connect after training has started, lose its socket, or switch from WebSocket to Server-Sent Events. Replaying every event from the beginning is slower and makes reconnect behavior fragile.
**How it works:** The API exposes run state and events separately. The browser selects a run, loads its state, then subscribes to the versioned stream and applies only events for that run with increasing sequence numbers. On a reconnect it can fetch the state again and resume from the latest sequence. The server's state hub also bounds each subscriber queue so a disconnected tab cannot retain unlimited messages.
**Tiny example:** A new tab loads the current walk-forward fold counts from the snapshot and then receives the next `fold_finished` event without rerunning a model.
**In our code:** `src/srp/live/state.py::EventHub` and `src/srp/live/server.py` stream routes.
**Common mistake:** Treating a reconnect as permission to invent missing intermediate values. State is reloaded from recorded facts instead.
**Quick check:** Does the dashboard fit a model to build a snapshot?
No. Snapshots summarize run events and persisted artifacts.

### Artifact APIs and honest empty states
**One-line definition:** An artifact endpoint serves a bounded view of data that the research run actually saved.
**Why it matters here:** A chart can look convincing even when it is disconnected from the experiment. Reproducibility requires the displayed curve, row count, and metrics to trace back to a selected run.
**How it works:** Each request includes a run ID and an artifact name, and the API resolves it inside that run's directory before reading it. Tabular responses are sampled to a requested point limit, while CSV and JSON artifacts are exposed through explicit routes. When no run is selected, the UI shows empty or unavailable states and explains that it needs recorded output; it does not create placeholder market prices or forecasts.
**Tiny example:** The price panel requests a ticker parquet file from the active run, then displays the returned observation count and source. A missing file produces an unavailable state.
**In our code:** `src/srp/live/server.py` artifact routes and `web/src/components/useRunData.ts`.
**Common mistake:** Filling a blank panel with random numbers to make a demo feel alive.
**Quick check:** Can the endpoint read `../../secrets.txt` as an artifact?
No. Artifact paths are restricted to files beneath the selected run.

### Rendering large time series
**One-line definition:** Downsampling preserves the shape of a long series while reducing how many points the browser must draw.
**Why it matters here:** A decade of daily data is modest, but many linked charts and fast event updates can still consume rendering time and memory. A dashboard should remain responsive without changing the saved research result.
**How it works:** The Live Lab uses Largest-Triangle-Three-Buckets (LTTB) to select representative points for display, and uPlot's fast series path for dense time series. Plotly chart types load through separate bundles when the relevant panel is visible and requested; the financial, Cartesian, and WebGL bundles are not part of the initial app bundle. `IntersectionObserver` avoids preparing expensive charts far below the viewport. UI event updates are batched and the event buffer is capped.
**Tiny example:** The unit test reduces 100,000 input observations to at most 2,000 selected points while retaining the endpoints.
**In our code:** `web/src/components/lttb.ts`, `FastSeries.tsx`, and `Plot.tsx`.
**Common mistake:** Downsampling the source parquet before analysis. Sampling is a display operation only.
**Quick check:** Do bootstrap calculations use the points displayed in the chart?
No. Statistical results use the saved full-resolution return series.

### Linked controls and replay
**One-line definition:** Linked controls make all panels describe the same selected run, asset, date interval, and event time.
**Why it matters here:** If a user changes a ticker in one panel but the fold or backtest view still shows a different asset, the display can imply a comparison that never happened.
**How it works:** A small Zustand store holds the active run, ticker, selected fold, time range, theme, connection status, and replay state. The dashboard's run chooser resets stale run state. Date brushing can update the shared time range, and fold buttons link back to prediction dates. The grid saves panel positions locally and imports only known panel IDs with numeric coordinates. Replay applies the recorded events at 1×, 4×, or 16× speed; it does not execute the pipeline again.
**Tiny example:** Selecting fold 8 updates the run state used by the walk-forward and prediction panels, while the global date range filters the price and equity curves.
**In our code:** `web/src/store.ts` and `web/src/App.tsx`.
**Common mistake:** Using a replay timer to call the training endpoint repeatedly.
**Quick check:** Does event replay change the saved run artifacts?
No. It only reconstructs the displayed state.

### Daily paper observer
**One-line definition:** The paper observer stores a forecast and later pairs it with the exact next-session outcome.
**Why it matters here:** A paper feed is useful only if it makes the forecast horizon explicit and preserves mistakes as well as hits. Replacing old forecasts after prices move would create hindsight bias.
**How it works:** The local-only observer polls adjusted daily data no more frequently than its configured interval, respects the NYSE session calendar, retrains at a configured session cadence, and appends a prediction row with its target date. When that date has a close, it appends a separate outcome row keyed to the original prediction. The endpoints do not include a broker or order-submission interface. The dashboard labels its hit rate as based on resolved observations, not a backtest or expected future accuracy.
**Tiny example:** A Monday forecast stays in the JSONL ledger; after Tuesday's session the realized Monday-close-to-Tuesday-close return is appended as its outcome.
**In our code:** `src/srp/live/market.py::LiveMarketObserver` and `tests/test_market.py`.
**Common mistake:** Counting an unresolved forecast as a losing result or silently revising its direction.
**Quick check:** Does “paper” mean the observer submits a small live order?
No. It stores forecasts and outcomes only.
