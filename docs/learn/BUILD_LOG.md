# Build log

## Phase 1 — repository foundation
- Initialized the repository and committed the architecture, data-flow, risk, and phase plan before implementation.
- Added strict Pydantic settings, YAML defaults, and exact dependency pins; the LSTM dependency is an explicit extra so CPU installs do not download a large framework unnecessarily.
- The first config test exposed recursive assignment from a Pydantic after-validator; normalization now uses `object.__setattr__`, and all 3 configuration tests pass.
- The parsed default specifies 7 tickers, 1,260 initial training observations, and 10,000 bootstrap resamples; these values came from executing the loader.

## Phase 2 — data layer
- Added yfinance 1.8.0 downloads with explicit adjusted-price and MultiIndex handling, retry/backoff, cache-first loading, parquet plus digest metadata, universe files, and NYSE/NSE session validation.
- A cache round-trip initially differed because parquet restores the named date index without its in-memory frequency annotation; cache writes now standardize the index name and the test compares the persisted values rather than transient frequency metadata.
- All 11 current tests pass. A live AAPL request for 2025-01-02 through 2025-01-10 returned 5 bars (through 2025-01-08), confirming the adjusted close pipeline works against Yahoo data.
- A full-history audit found Yahoo cache rows with all OHLCV fields missing on the 2026-05-25 and 2026-09-07 U.S. market holidays. They are now reported and removed before feature engineering; a regression test confirms this happens under the default `warn` policy.

## Phase 3 — feature engineering and observer foundation
- Added backward-looking return, trend, volatility/range, momentum/oscillator, volume, market-context, and calendar features with next-session log-return and sign targets; market context is delayed for NSE symbols.
- Added a future-perturbation test across all 7 feature families plus a name-based target-leakage sanity guard; all 12 feature/event tests pass.
- Added versioned Pydantic event envelopes, a bounded background dispatcher, recorder, replay, and real data/feature stage events. Critical boundaries block under backpressure; progress and resource events can be dropped.
- The first 5% observer-overhead check measured 26.2% because feature summaries were built even without a listener. Moving summary construction behind the subscriber check brought the benchmark back under the 5% budget while keeping outputs identical.

## Phase 4 — models and walk-forward validation
- Added zero, training-mean, momentum, Ridge, Logistic, batched Random Forest, optional LightGBM, and PyTorch LSTM implementations behind one fit/predict/probability/importance/save interface.
- Walk-forward folds now support expanding and rolling histories, per-refit test blocks, a purge gap, OOS prediction metrics, fold events, and an RF grid search confined to inner chronological splits.
- LSTM scaling is fitted only on the supplied training window; training uses chronological validation, gradient clipping, a plateau scheduler, early stopping, deterministic seeds, CPU/GPU selection, and regression/classification losses.
- Early tests exposed too-small config-valid train windows and a mistaken hand-computed RMSE expectation; fixtures now use valid chronology and the RMSE/R² assertions match the executed formula. Ruff and mypy both pass; 34 tests pass after this phase.

## Phase 5 — backtesting
- Added sign, threshold, probability-scaled, long-only, and volatility-targeted positions; close-to-close and next-open accounting; turnover commissions/slippage, short borrow, financing, evented daily ledgers, trade logs, and equal-weight portfolio aggregation.
- Implemented the requested return, risk, drawdown, exposure, turnover, tail, VaR/CVaR, beta, and alpha metrics with hand-computed checks and a known-answer timing test.
- The first kurtosis assertion expected the biased moment estimate (-1.2) while pandas reports the unbiased Fisher excess estimate (-6.0) for four symmetric observations; the test now checks the implementation's sample statistic.
- The Campbell-Thompson benchmark expands using only realized labels before each prediction date, including daily updates inside a test block; tests assert chronology and exact benchmark alignment.

## Phase 6 — Monte Carlo and inference
- Added corrected Politis–White/Patton block-length selection, paired stationary and circular block bootstrap distributions, percentile intervals, and a bounded 1,000-path wealth fan reservoir.
- Added skew/kurtosis-adjusted probabilistic and deflated Sharpe estimates, minimum track record length, a cost-aware circular-shift null, and sensitivity grids that require separate walk-forward forecasts for every refit frequency.
- Metric distributions keep every requested resample; fan-chart percentiles use a reproducible reservoir so memory does not grow with the full 10,000 path count. Added deterministic fixtures for pairing, seeding, trial deflation, null shifts, and sensitivity costs.

## Phase 7 — observable Live Lab and paper observer
- Added the loopback-only FastAPI dashboard API, bounded event state hub, snapshot plus WebSocket/SSE deltas, sampled artifact reads, analysis endpoints, and append-only event replay.
- Built the React/TypeScript Live Lab with 11 linked panels, run comparison, global date filtering, fold navigation, layout import/export, learning-note help, bounded UI event batching, LTTB downsampling, and on-demand chart bundles.
- Added the paper-only daily market observer and prediction/outcome ledger. A fixture verifies one forecast per session, no duplicate writes, and resolution against the configured next-session label; there is no broker adapter.
- A later market-timing review found that an in-progress Yahoo daily bar could be treated as a final close. The observer now waits through the open session both before issuing a forecast and before resolving an outcome; the expanded deterministic fixture verifies the open-to-close transition.
- Added state checkpoints every 5,000 accepted events with event-log offsets. On server restart, the Live Lab restores the latest bounded state and applies only later events; recorder tests compare that reconstruction with the live reducer.
- Browser smoke testing caught unstable empty-array selectors that caused a React render loop. Stable defaults fixed it; Playwright then confirmed all 11 panels mount, and the frontend unit tests and production build pass.
- Added an opt-in Playwright path using `SRP_E2E_RUN_ID`; after the actual configured run completes it will select saved artifacts and capture the dashboard and paper-observer panels for review.
- The full Python suite now reports 57 passed and one skipped optional LSTM test; Ruff, mypy, generated event-type checks, config validation, and API tests pass. The 7-instrument default historical run is in progress before result claims are added.

## Phase 8 — reporting and CLI foundation
- Added run-scoped artifact directories with resolved YAML, environment/Git provenance, per-symbol data fingerprints, atomic JSON writes, append-only events, and a final drained-dispatch snapshot.
- Wired the single pipeline from cache-first data through OOS forecasts, cost-aware daily ledgers, paired portfolio results, optional Monte Carlo/sensitivity passes, figures, Markdown/HTML reports, and the CLI/replay commands.
- Added an injected-bars integration test so the complete artifact contract can be checked without making a market-data request; `srp run-all --live` remains pending until the API/frontend phase is connected.
- The end-to-end fixture exposed a duplicate ticker column and a target/timing mismatch; prediction artifacts now reuse their ticker field, classification folds use probability metrics, and next-open runs train on open-to-close targets. The full current suite has 51 passing tests and one expected skip when the optional PyTorch extra is absent.

## Phase 9 — real-data run and evidence
- A configured Yahoo run verified 3,746 daily rows per instrument, but its initial pass was interrupted before results were complete. A subsequent full pass showed that two empty holiday rows poisoned 200-session rolling features and truncated OOS predictions at 2026-05-21 despite price files continuing to 2026-11-20.
- The interrupted attempts are marked `cancelled` and are not used as evidence. Validation now removes and records all-empty OHLCV rows before feature construction. The regression test covers the default warning policy.
- The corrected full run `3f0c0c320b84` completed with data through 2026-11-20 and 2,282 OOS forecasts through 2026-11-19. It records 10,000 bootstrap paths, 1,000 circular shifts per asset, 60 sensitivity cells, six tried RF configurations, and 654 fits. The run has no data-quality errors; its warnings and fingerprints are saved with the artifacts.
- The historical six-asset portfolio reported 7.73% CAGR, 0.55 Sharpe, and -18.54% maximum drawdown. The stationary-bootstrap Sharpe interval was 0.08–1.08, DSR was 0.52 across 11 trials, and no per-asset circular-shift p-value was below 0.05. Forecast metrics were close to a zero-return baseline, and the RF lagged the training-mean baseline in the shared-date SPY model race; see `12_RESULTS_EXPLAINED.md` for the full cautious interpretation.
- Real-run Playwright capture exposed a React render failure when the Monte Carlo panel displayed the `{stationary, circular}` block-length object as text. The panel now renders both lengths explicitly. After rebuilding the production web bundle, both browser checks passed and the dashboard and paper-observer screenshots were visually reviewed.
- Visual review also found restored finished runs showing `0%` overall progress because stage-completion events carry no percentage field. The control panel now derives its percentage from completed stages; the saved-run browser check asserts `100%`. Fold snapshot observations are consolidated into one chart series instead of one trace per fold.
- Final repository verification: 58 Python tests passed and one optional LSTM test was skipped; Ruff, mypy, generated event types, config validation, `git diff --check`, the production web build, and both Playwright checks passed.
- README, phase plan, and results note now describe the completed build and actual run. LightGBM and LSTM remain optional and were not installed for this run.
