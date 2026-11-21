# Architecture and completed build plan

All nine planned build phases are implemented. The project has a reproducible real-data run and saved Live Lab evidence. The current implementation and phase history are captured in Git commits and in `docs/learn/BUILD_LOG.md`.

## Architecture

The `srp` package separates configuration, adjusted data acquisition and quality checks, feature construction, model fitting, chronological validation, portfolio accounting, statistical evaluation, reporting, and local observation. Pydantic configuration and typed Pydantic events connect the CLI, Streamlit interface, run pipeline, and Live Lab. Each feature row at close *t* is paired with an explicit forward return ending at *t+1*. Walk-forward preprocessing and model selection use training data only and respect chronological purge gaps.

Each run writes an isolated directory with resolved configuration, data fingerprints, model provenance, adjusted prices, features, held-out predictions, daily ledgers, metrics, uncertainty outputs, figures, Markdown/HTML reports, and an append-only `events.jsonl` stream. The Live Lab restores a bounded snapshot and event-log offset, then applies later WebSocket or SSE events. Its market observer is daily, paper-only, waits for market close, and records forecasts and resolved outcomes without a broker connection.

## Completed phases

1. **Repository foundation:** pinned package and frontend dependencies, validated YAML settings, logging, Git history, and architecture notes.
2. **Data layer:** adjusted Yahoo Finance downloads, Parquet caching, universe/session handling, and persisted data-quality diagnostics.
3. **Features and event core:** backward-looking features and labels, leakage checks, typed events, bounded dispatch, and recorder/replay.
4. **Models and validation:** baselines, Ridge, Random Forest, optional LightGBM/LSTM, chronological walk-forward folds, purge gaps, and training-only preprocessing.
5. **Backtesting:** position rules, timing, costs, benchmark-relative analysis, daily ledgers, and risk/return metrics.
6. **Uncertainty and inference:** paired stationary/circular bootstrap, path fans, null shifts, PSR/DSR/MTRL, and sensitivity analysis.
7. **Live Lab:** loopback API, event recovery and streaming, 11 linked dashboard panels, replay and run comparison, plus the daily paper observer.
8. **Reporting and interfaces:** artifact manifests, Markdown/HTML report, CLI, Streamlit page, Dockerfile, generated event types, CI, and documentation.
9. **Real-data run and evidence:** corrected empty-holiday-bar handling, completed configured run `3f0c0c320b84`, results interpretation, and browser-captured Live Lab screenshots.

## Validation and known limits

The source includes numerical, leakage, chronology, event recovery, API, and frontend checks. The final Python suite completed with 58 passing tests and one expected skip for the optional LSTM dependency. Ruff, mypy, generated TypeScript event types, config validation, and whitespace checks pass. The frontend production build and both saved-run Playwright checks pass with the completed real run.

Research outputs remain sensitive to vendor data revisions, model and strategy choices, universe selection, and cost assumptions. Yahoo Finance history is not a point-in-time survivorship-free database. VIX is used as context rather than an investable asset. Statistical results describe this sample and do not guarantee future returns. The optional LightGBM and LSTM estimators were not installed for the completed run and are recorded as unavailable in its artifacts.

The completed run's metrics and limitations are described in [`docs/learn/12_RESULTS_EXPLAINED.md`](learn/12_RESULTS_EXPLAINED.md). The full build record is [`docs/learn/BUILD_LOG.md`](learn/BUILD_LOG.md).
