# Engineering practices

### Configuration-driven runs
**One-line definition:** Run settings live in a validated YAML file instead of being hidden in source edits.
**Why it matters here:** Each result needs a reproducible record of universe, dates, model, and costs.
**How it works:** Pydantic rejects unknown keys and invalid ranges; `load_config` reads YAML into typed nested settings shared by the CLI and app.
**Tiny example:** Running the current loader reports 7 tickers, 1,260 initial training rows, and 10,000 bootstrap resamples.
**In our code:** `src/srp/config.py::load_config`
**Common mistake:** Silently accepting an unknown key can make a typo look like an intentional experiment.
**Quick check:** What does the loader do with an unrecognized setting?
It rejects the configuration.

### Reproducible run artifacts
**One-line definition:** A run artifact tree saves the resolved settings, data identity, predictions, decisions, metrics, and reports needed to inspect one experiment later.
**Why it matters here:** A return chart is not reproducible evidence unless a reviewer can connect it to the exact inputs, model settings, software, and code revision.
**How it works:** The run manager creates a unique UTC-stamped directory, writes normalized YAML and a manifest before downloading or fitting, and stores a SHA-256 fingerprint for each input frame. Each asset gets a feature and OOS prediction ledger, folds, trade log, and daily backtest; portfolio and statistical outputs sit beside those records. JSON files are written atomically through a temporary path. A versioned JSONL event stream records progress and the final state is snapshotted after dispatch drains. Failures leave a `failure.json` and a `run_failed` event in the same directory.
**Tiny example:** The injected 360-session integration fixture writes a manifest, multi-asset prediction parquet, metrics JSON, equity HTML, report, and replayable stream in one isolated directory.
**In our code:** `src/srp/reporting/session.py::create_run_session`
**Common mistake:** Overwriting one `latest_results.csv` file and losing the configuration that produced it.
**Quick check:** Does each run retain the exact resolved YAML and Git revision?
Yes, when the workspace has Git metadata.

### One pipeline, many interfaces
**One-line definition:** A single callable research pipeline keeps CLI, dashboard, replay, and live monitoring behavior consistent.
**Why it matters here:** If each interface implements feature generation or backtesting on its own, the same ticker and date can produce different results.
**How it works:** `execute_research` accepts validated config, a run session, and optionally injected OHLCV frames. It validates data, assembles features, generates chronological OOS predictions, applies backtest costs, calculates uncertainty, writes artifacts, and emits the same event contract regardless of caller. The optional frame injection makes integration tests deterministic without a network dependency. `run_statistics=False` skips the costly inferential passes while leaving prediction and portfolio artifacts available; ordinary research runs keep them enabled. Events are observers: they report stages and results without changing the numerical pipeline outputs.
**Tiny example:** The CLI's `run` command and the synthetic integration test both call `execute_research`; only their input source and run settings differ.
**In our code:** `src/srp/pipeline.py::execute_research`
**Common mistake:** Copying data-fetch and backtest logic into a UI callback so it drifts from batch results.
**Quick check:** Can the same pipeline run with injected bars and with the configured market-data service?
Yes.
