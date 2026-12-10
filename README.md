<div align="center">

# 📈 `srp` — Stock Return Predictor
### A Leakage-Aware Research Framework for Return Forecasting, Walk-Forward Backtesting & Statistical Inference

**Test whether daily market features actually beat a naive baseline — before trusting any backtest.**

[![CI](https://github.com/FreakyAdy/Stock-Return-Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/FreakyAdy/Stock-Return-Predictor/actions/workflows/ci.yml)
[![Python Tests](https://img.shields.io/badge/pytest-58%20passed%20%7C%201%20skipped-brightgreen.svg)](tests/)
[![Coverage Target](https://img.shields.io/badge/coverage%20gate-85%25-brightgreen.svg)](pyproject.toml)
[![Type Checked](https://img.shields.io/badge/mypy%20%2B%20ruff-passing-brightgreen.svg)](pyproject.toml)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)](pyproject.toml)
[![Frontend](https://img.shields.io/badge/Live%20Lab-React%2019%20%7C%2011%20Panels-purple.svg)](#-live-lab--paper-market-observer-srp-live)
[![Docker](https://img.shields.io/badge/docker-multi--stage-2496ED.svg)](Dockerfile)
[![Learning Notes](https://img.shields.io/badge/docs-17%20curriculum%20notes-orange.svg)](docs/learn/00_START_HERE.md)

<p align="center">
  <a href="docs/learn/12_RESULTS_EXPLAINED.md"><b>📄 Read Run Analysis (3f0c0c320b84)</b></a> •
  <a href="docs/learn/00_START_HERE.md"><b>📚 Learning Curriculum</b></a> •
  <a href="#-quick-demo">Quick Demo</a> •
  <a href="#-why-srp">Why srp</a> •
  <a href="#-empirical-benchmark-run-3f0c0c320b84-20122026">Empirical Run</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-live-lab--paper-market-observer-srp-live">Live Lab</a>
</p>

<br>

<p align="center">
  <img src="docs/evidence/live-lab-real-run.png" alt="SRP Live Lab — 11-panel research telemetry dashboard showing completed real-data run 3f0c0c320b84" width="100%" style="border-radius: 12px; box-shadow: 0 12px 40px rgba(0,0,0,0.5);">
</p>

> **🔬 Research & Engineering Tool Only** — `srp` is a reproducible quantitative research framework with a local loopback Live Lab (`http://127.0.0.1:8765`) and a daily paper-only market observer. It has **no brokerage connection or order-submission interface**, and historical simulations are **not investment advice or a promise of future returns**.

</div>

---

## ⚡ Quick Demo

Validating a configuration, executing an end-to-end chronological research run, and inspecting telemetry in the Live Lab:

```powershell
$ uv run srp config-check --config configs/default.yaml
$ uv run srp run --config configs/default.yaml
$ uv run srp live --runs-dir runs
```

```text
{
  "run_id": "3f0c0c320b84",
  "first_date": "2012-01-03",
  "last_date": "2026-11-20",
  "tickers": ["SPY", "QQQ", "AAPL", "MSFT", "JPM", "XOM"],
  "model": "random_forest",
  "task": "regression",
  "observations": 2282,
  "model_fits": 654,
  "configurations_tried": 6,
  "bootstrap_paths": 10000,
  "sensitivity_cells": 60,
  "portfolio_metrics": {
    "total_return": 0.9630937056156414,
    "cagr": 0.07733139563476654,
    "sharpe": 0.5532658567051305,
    "max_drawdown": -0.18538228122886846
  },
  "sharpe_inference": {
    "probabilistic_sharpe_ratio": 0.9535444495251715,
    "deflated_sharpe_ratio": 0.5231405122878142,
    "minimum_track_record_length": 2186.940884077021,
    "trials": 11
  }
}
Report: C:\Work\Stock Return Predictor\runs\20261121T004516Z_3f0c0c320b84\report\report.md
```

---

## 💡 Why `srp`?

In quantitative ML research, attractive equity curves are easy to produce by accident. Standard notebooks routinely suffer from **lookahead leakage**, **training-set scaling leaks**, **zero-cost backtests**, and **unadjusted multiple-testing bias**.

`srp` enforces strict temporal hygiene and statistical skepticism from raw bar download through final inference:
* **Leakage Prevention by Construction**: Every feature row at close $t$ uses backward-looking rolling/EWMA statistics only, paired with an explicit executable forward return ending at $t+1$ (`close_to_close` or `next_open`). `validate_feature_columns()` blocks any `target_*` or suspicious `future`/`lead`/`label` column names from entering `X`.
* **Chronological Walk-Forward & Purge Gaps**: Expanding or rolling folds respect an explicit `embargo` gap before every test slice, fit `SimpleImputer` / `StandardScaler` on training data only, and restrict nested `TimeSeriesSplit` hyperparameter search to the outer training window.
* **Honest Baseline & Null Benchmarking**: Every run races the active model against `zero`, training-`mean`, `momentum`, and `ridge`/`logistic` on identical SPY dates, and subjects portfolio returns to 10,000-path block bootstraps, 1,000 circular-shift permutations, Probabilistic/Deflated Sharpe Ratios (PSR/DSR), and a 60-cell cost/threshold/cadence sensitivity grid.

---

## 📊 Empirical Benchmark Run: `3f0c0c320b84` (2012–2026)

We ran `configs/default.yaml` on adjusted daily Yahoo Finance history from **2012-01-03 through 2026-11-20** across six investable assets (`SPY`, `QQQ`, `AAPL`, `MSFT`, `JPM`, `XOM`) with `^VIX` as a non-traded context series. The Random Forest regression run produced **2,282 one-session out-of-sample observations** (2017-10-23 to 2026-11-19) across **654 walk-forward fits**.

See the full interpretation in [`docs/learn/12_RESULTS_EXPLAINED.md`](docs/learn/12_RESULTS_EXPLAINED.md) and the saved run report (locally generated under `runs/20261121T004516Z_3f0c0c320b84/report/report.md`; `runs/` is gitignored).

```powershell
$ uv run srp run --config configs/default.yaml
```

<p align="center">
  <img src="docs/evidence/portfolio-bootstrap-fan.png" alt="Out-of-sample portfolio equity curve vs equal-weight benchmark, 10,000-path stationary bootstrap fan, and underwater drawdown" width="100%" style="border-radius: 10px;">
</p>

### Portfolio Simulation & Bootstrap Uncertainty (10,000 Paths)

| Metric | Observed Result | Stationary Bootstrap 95% CI (2.5% – 97.5%) | Median |
| :--- | :---: | :---: | :---: |
| **Cumulative Total Return** | **96.31%** | 0.61% – 291.68% | 95.72% |
| **CAGR** | **7.73%** | 0.07% – 16.27% | 7.70% |
| **Net Sharpe Ratio** | **0.55** | 0.08 – 1.08 | 0.56 |
| **Maximum Drawdown** | **-18.54%** | -39.28% – -14.51% | -22.78% |
| **Annualized Volatility / Sortino** | 15.68% / 0.82 | — | — |
| **Hit Rate / Beta / Alpha (vs. Benchmark)** | 52.63% / 0.52 / 1.23% | — | — |
| **Probabilistic Sharpe Ratio (PSR)** | **0.954** | Deflated Sharpe Ratio (DSR, 11 trials): **0.523** | — |
| **Minimum Track Record Length (MTRL)** | **2,187 obs** | Observed: **2,282 obs** (marginal margin) | — |

### Forecast Quality & Circular-Shift Null Tests by Asset

| Asset | OOS $n$ | Spearman IC | RMSE | Zero-Baseline RMSE | OOS $R^2_{\text{CT}}$ | Directional Acc. | Circular-Shift Sharpe ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPY`** | 2,282 | -0.0161 | 0.011926 | 0.011914 | -0.0032 | 51.9% | 0.207 ($p = 0.758$) |
| **`QQQ`** | 2,282 | +0.0050 | 0.014971 | 0.015005 | +0.0032 | 54.4% | 0.485 ($p = 0.226$) |
| **`AAPL`** | 2,282 | -0.0101 | 0.018972 | 0.018995 | +0.0004 | 51.8% | 0.765 ($p = 0.090$) |
| **`MSFT`** | 2,282 | +0.0271 | 0.018205 | 0.018240 | +0.0022 | 52.0% | 0.531 ($p = 0.134$) |
| **`JPM`** | 2,282 | -0.0115 | 0.017845 | 0.017800 | -0.0057 | 51.4% | 0.311 ($p = 0.479$) |
| **`XOM`** | 2,282 | -0.0058 | 0.018835 | 0.018717 | -0.0126 | 50.2% | -0.359 ($p = 0.796$) |

### Shared-Date `SPY` Model Race & Cost Sensitivity

<p align="center">
  <img src="docs/evidence/model-race-sensitivity.png" alt="SPY shared-date model race cumulative equity curves and Sharpe sensitivity heatmap across transaction costs and thresholds" width="100%" style="border-radius: 10px;">
</p>

| Contestant | Total Return | CAGR | Net Sharpe | Max Drawdown | Hit Rate | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mean`** (Expanding Training Mean) | **+209.04%** | **13.27%** | **0.755** | -33.72% | 54.91% | **Baseline Winner** |
| **`random_forest`** (150 Trees, Depth 6) | +21.12% | 2.14% | 0.207 | -36.29% | 51.36% | Executed |
| **`zero`** (Flat Cash Reference) | 0.00% | 0.00% | — | 0.00% | 0.00% | Executed |
| **`ridge`** ($\alpha = 10.0$, Scaled) | -31.32% | -4.06% | -0.125 | -35.90% | 47.59% | Executed |
| **`momentum`** (Sign of `ret_lag_1`) | -71.39% | -12.91% | -0.637 | -78.67% | 48.55% | Executed |
| **`lightgbm` / `lstm`** | — | — | — | — | — | Skipped (optional extras not installed) |

> **Honest Takeaway**: Even though the 6-asset portfolio ended with a 0.55 net Sharpe, **Random Forest did not beat the expanding training-mean baseline on `SPY`**, OOS $R^2$ values hover near zero, and **none** of the 1,000-resample circular-shift tests had an unadjusted $p < 0.05$. The framework records negative and inconclusive evidence transparently rather than hiding it.

---

## 🏗️ System Architecture

`srp` separates data acquisition, feature engineering, chronological validation, portfolio accounting, statistical inference, and live telemetry across a typed event-driven pipeline:

```mermaid
flowchart LR
    subgraph DATA["1. Ingestion, Cache & Leakage Guard"]
        A["Yahoo Finance / Universe"] --> B["SHA-256 Parquet Cache"]
        B --> C["OHLCV & Calendar Validator"]
        C --> D["71-76 Backward Features + t+1 Targets"]
    end

    subgraph ENGINE["2. Chronological Fit & Backtest"]
        D --> E["Walk-Forward Folds + Embargo"]
        E --> F1["Baselines (zero / mean / momentum)"]
        E --> F2["Linear (ridge / logistic)"]
        E --> F3["Trees & DL (RF / LightGBM / LSTM)"]
        F1 --> G["Cost-Aware Backtester & Equal-Weight Portfolio"]
        F2 --> G
        F3 --> G
    end

    subgraph INFERENCE["3. Inference, Telemetry & UI"]
        G --> H["Block Bootstrap, Null Shifts, PSR/DSR/MTRL & Sensitivity"]
        E --> I["Bounded EventBus -> events.jsonl + Snapshots"]
        H --> I
        I --> J["React Live Lab (11 Panels) / Streamlit / Markdown & HTML"]
    end
```

### Reproducible Run Directory Layout

Every `srp run` creates an immutable timestamped artifact bundle under `runs/<timestamp>_<run_id>/`:

```text
runs/<timestamp>_<run_id>/
├── manifest.json                   # Git revision, Python/package versions, seeds, platform
├── config.resolved.yaml            # Fully validated AppConfig snapshot
├── data_quality.json               # OHLCV integrity issues (empty bars, duplicates, absurd moves)
├── summary.json                    # Top-level portfolio, forecast, and Sharpe inference summary
├── events.jsonl                    # Append-only versioned event stream (schema v1)
├── snapshots/state_*.json          # Checkpointed RunState snapshots every 5,000 events + log offset
├── data/<TICKER>.json              # Per-ticker row counts, date bounds, SHA-256 fingerprints
├── prices/<TICKER>.parquet         # Validated adjusted OHLCV bars
├── features/<TICKER>.parquet       # Engineered feature matrix + aligned forward targets
├── predictions.parquet             # Concatenated held-out OOS forecasts across all tickers
├── fold_metrics.csv                # Per-fold train/test ranges, embargo, IC, RMSE, accuracy
├── feature_importance.csv          # Impurity / coefficient feature importance per fold
├── permutation_importance.csv      # Held-out permutation importance scores
├── backtests/<TICKER>_daily.parquet & _trades.csv
├── portfolio_daily.parquet & portfolio_trades.csv & portfolio_metrics.json
├── forecast_metrics.csv & forecast_metrics.json
├── model_race.csv, model_race_metrics.json, model_race_unavailable.json
├── monte_carlo/
│   ├── block_lengths.json          # Politis-White-Patton optimal stationary & circular block lengths
│   ├── stationary_metrics.parquet & circular_metrics.parquet
│   ├── paired_differences.parquet  # Strategy minus benchmark bootstrap distributions
│   ├── wealth_fan.parquet          # 5th, 25th, 50th, 75th, 95th percentile wealth paths
│   ├── confidence_intervals.csv    # 2.5%, median, 97.5% intervals
│   ├── permutation_tests.json      # Per-asset circular-shift null test results
│   ├── significance.json           # PSR, DSR, MTRL, expected max null Sharpe
│   └── sensitivity.csv             # Grid over refit_frequency x total_cost_bps x threshold
├── figures/                        # Portable Plotly equity_curve.html & wealth_fan.html
└── report/                         # Self-contained report.md & report.html
```

---

## 🎯 Core Capabilities & Pipeline Taxonomy

### 1. Data Layer & Quality Policy ([`src/srp/data/`](src/srp/data/))
* **Cache-First Downloader** ([`cache.py`](src/srp/data/cache.py), [`downloader.py`](src/srp/data/downloader.py)): Retries Yahoo Finance adjusted OHLCV downloads with exponential backoff; stores Parquet + JSON provenance with 24-hour TTL and SHA-256 integrity verification on read.
* **Calendar & OHLCV Validation** ([`validation.py`](src/srp/data/validation.py)): Checks NYSE or NSE (`.NS` suffix) session calendars via `pandas-market-calendars`, flags empty OHLCV placeholder bars, non-monotonic or duplicate dates, zero-volume streaks, missing sessions, and absurd single-day returns (`> 40%`), governed by `validation_policy` (`fail`, `warn`, or `drop`).

### 2. Leakage-Guarded Feature Engineering ([`src/srp/features/`](src/srp/features/))
Produces **76 backward-looking stationary features** per non-benchmark ticker (**71** for `SPY`) with configurable `warmup` masking (default `200` sessions) and `validate_feature_columns()` leak detection:

| Feature Family | Engineered Features | Scope & Notes |
| :--- | :--- | :--- |
| **Lagged Returns** | `ret_lag_1` … `ret_lag_20` | Configurable `return_lags` (1–100); `ret_lag_1` ends at close $t$. |
| **Trend & Crossovers** | `price_sma_{5,20,50,200}`, `price_ema_{12,26,50}`, `sma_cross_{5_20,20_50,50_200}` | Normalized ratios only (`close / ma - 1`); zero raw price levels enter `X`. |
| **Volatility & Range** | `vol_{5,10,20,60}`, `vol_ratio_{5_20,20_60}`, `range_parkinson_20`, `range_garman_klass_20` | Close-to-close realized vol + OHLC range volatility estimators. |
| **Momentum & Mean Reversion** | `mom_{5,10,20,60,120}`, `rsi_14`, `macd_norm`, `macd_signal_norm`, `macd_hist_norm`, `bollinger_pct_b`, `price_z_{20,60}`, `rolling_skew_{20,60}`, `rolling_kurtosis_{20,60}` | Wilder RSI, price-normalized MACD, Bollinger %B, trailing z-scores, higher moments. |
| **Volume & Notional Flow** | `volume_z_{20,60}`, `volume_ratio_{20,60}`, `dollar_volume_z_{20,60}`, `obv_change_20` | Log-volume & log-dollar-volume z-scores plus signed OBV flow ratio. |
| **Market & VIX Context** | `spy_return_1`, `spy_vol_{5,20}`, `beta_spy_60`, `corr_spy_60`, `vix_level_z_252`, `vix_change_{1,5}` | Benchmark & VIX context automatically lagged 1 extra session for `.NS` listings. |
| **Cyclical Calendar** | `dow_{sin,cos}`, `month_{sin,cos}`, `month_day_{sin,cos}`, `turn_of_month` | Smooth periodic encodings + first/last 3 calendar days indicator. |

### 3. Models & Chronological Validation ([`src/srp/models/`](src/srp/models/), [`src/srp/validation/`](src/srp/validation/))

| Component | Supported Variants | Details |
| :--- | :--- | :--- |
| **Estimators (8)** | `zero`, `mean`, `momentum`, `ridge`, `logistic`, `random_forest`, `lightgbm`, `lstm` | All stateful preprocessing (`SimpleImputer`, `StandardScaler`) is fitted strictly inside each training fold. |
| **Walk-Forward Modes** | `expanding`, `rolling` | Configurable `initial_train_size` (1260), `test_size` (21), `refit_frequency` (21), `embargo` (1), and `rolling_window`. |
| **Hyperparameter Tuning** | Nested `TimeSeriesSplit` (`tune: true`) | Searches Random Forest grid (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`) inside outer training slices only. |
| **Optional Extras** | `lightgbm`, `lstm` (PyTorch) | PyTorch `LSTMModel` includes chronological validation early stopping, deterministic seeding, and epoch event streaming. |

### 4. Cost-Aware Backtesting & Statistical Inference ([`src/srp/backtest/`](src/srp/backtest/), [`src/srp/montecarlo/`](src/srp/montecarlo/))
* **Signal Rules**: `sign`, `threshold`, `probability` ($2p - 1$), `volatility_target` (scaled to `target_annual_volatility` capped by `leverage_cap`), `long_only`.
* **Execution & Frictions**: `close_to_close` or `next_open` return alignment; `commission_bps` (2.0), `slippage_bps` (1.0), short `borrow_annual_rate` (3.0%/yr), and `financing_annual_rate` on leverage `> 1.0`.
* **Portfolio & Risk Metrics**: Total return, CAGR, annualized return/vol, Sharpe, Sortino, Calmar, max drawdown & duration, hit rate, profit factor, avg win/loss, skew, excess kurtosis, 95/5 tail ratio, VaR 95%, CVaR 95%, turnover, exposure, beta & annualized alpha vs. benchmark.
* **Uncertainty & Multiple Testing**: Politis–White–Patton automatic block-length selection, stationary & circular block bootstrap (10,000 resamples), circular-shift null test (1,000 resamples), Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR), Minimum Track Record Length (MTRL), and multi-dimensional sensitivity grid.

---

## 🚀 Quick Start

### Installation

Requires **Python 3.11–3.14**, [`uv`](https://docs.astral.sh/uv/), and **Node.js 24+** (only needed to rebuild or test the React frontend).

```powershell
# 1. Clone and install core + dev dependencies
git clone https://github.com/FreakyAdy/Stock-Return-Predictor.git
cd Stock-Return-Predictor
uv sync --extra dev

# Optional: install gradient boosting and/or PyTorch LSTM estimators
uv sync --extra dev --extra lightgbm
uv sync --extra dev --extra lstm
```

If rebuilding the React Live Lab frontend (`web/dist/` is served by `srp live`):

```powershell
cd web
npm ci
npm run build
cd ..
```

### CLI Commands (`srp`)

```powershell
# Validate a YAML configuration and print normalized settings
uv run srp config-check --config configs/default.yaml

# Run end-to-end research pipeline (add --skip-statistics for fast smoke runs)
uv run srp run --config configs/default.yaml
uv run srp run --config configs/rf_walkforward.yaml --output-dir runs

# Run full experiment AND stream live events to http://127.0.0.1:8765
uv run srp run-all --live --config configs/default.yaml

# Serve the local-only Live Lab dashboard over saved runs
uv run srp live --runs-dir runs --port 8765

# Replay a persisted events.jsonl stream at scaled speed
uv run srp replay runs/<run_dir>/events.jsonl --speed 4.0

# Regenerate or verify TypeScript event types from Pydantic EventEnvelope schema
uv run srp types
uv run srp types --check
```

### Included Configuration Profiles (`configs/`)

| Config File | Model | Validation Setup | Use Case |
| :--- | :--- | :--- | :--- |
| [`configs/default.yaml`](configs/default.yaml) | `random_forest` | Expanding (1260/21/21, embargo 1) + 10k MC + 60-cell sensitivity | Full benchmark research run |
| [`configs/rf_walkforward.yaml`](configs/rf_walkforward.yaml) | `random_forest` | Expanding (1260/21/21, embargo 1) | Fast RF walk-forward profile |
| [`configs/lstm_walkforward.yaml`](configs/lstm_walkforward.yaml) | `lstm` | Expanding (1260/21/21, embargo 1), window 20, 30 epochs | Sequence model profile (requires `--extra lstm`) |

### Streamlit Interface & Docker

```powershell
# Launch the lightweight Streamlit research & learning-notes explorer
uv run streamlit run src/srp/app/streamlit_app.py

# Or build and run the multi-stage container (Node 24 frontend build + Python 3.11 uv runtime)
docker build -t srp .
docker run --rm -v "${PWD}/runs:/app/runs" srp run --config configs/default.yaml
```

---

## 📡 Live Lab & Paper Market Observer (`srp live`)

`srp live` starts a **loopback-only** FastAPI server (`127.0.0.1:8765`, rejecting non-loopback hosts) backed by an asynchronous `EventBus` (lossless delivery for critical lifecycle events, graceful drop policy for high-frequency non-critical events), append-only `events.jsonl`, and checkpointed state snapshots for instant recovery.

### 11 Linked Dashboard Panels ([`web/src/panels/`](web/src/panels/))

The React 19 + TypeScript + `react-grid-layout` + Plotly/uPlot (`LTTB` downsampled) dashboard provides drag-and-drop layout persistence, dark/light themes, layout JSON import/export, side-by-side run comparison, `4x` saved-event replay, and keyboard shortcuts (`?` help, `r` replay, `Esc` close):

| Panel | Purpose |
| :--- | :--- |
| **1. Control Room** | Run progress (7/7 stages), event sequence counter, CPU/RAM/GPU resource sampling, quality warnings, run trigger & cancellation |
| **2. Data Explorer** | Adjusted OHLCV / candlestick view, rolling volatility, return histogram vs. normal, Q-Q plot, ADF stationarity test, cross-asset correlations |
| **3. Feature Lab** | Time-series inspection across all 71–76 features linked to out-of-sample forecast dates |
| **4. Walk-forward** | Chronological fold timeline across all 654 folds with train/test ranges, embargo, and fold-level IC/RMSE |
| **5. Training Monitor** | Live tree batch growth (`oob_score`) for Random Forest or epoch train/validation loss curves for LSTM |
| **6. Prediction Quality** | WebGL (`scattergl`) predicted vs. realized log-return scatter, OOS count, mean forecast vs. mean realized |
| **7. Backtest Replay** | Net-of-cost portfolio equity curve vs. benchmark with interactive session scrubber |
| **8. Monte Carlo Theater** | 10,000-path stationary & circular block bootstrap wealth percentile fan + PW optimal block lengths |
| **9. Inference & Sensitivity** | PSR, DSR, MTRL, trial count, and interactive Sharpe heatmap over `cost_bps x threshold` |
| **10. Model Race** | Shared-date cumulative net equity comparison (`mean`, `random_forest`, `zero`, `ridge`, `momentum`, optional `lightgbm`/`lstm`) |
| **11. Live Market** | Daily **paper-only** observer polling NYSE close-gated bars with forward prediction vs. outcome ledger |

### Daily Paper Market Observer

<p align="center">
  <img src="docs/evidence/live-lab-paper-observer.png" alt="SRP Live Market panel showing paper-only observation banner, NYSE schedule, and forward forecast ledger" width="85%" style="border-radius: 10px;">
</p>

* **Paper Observation Only**: Enforces `paper_only: True` with zero brokerage API or order-routing code.
* **Session-Gated Settlement**: Enforces `poll_seconds >= 300`, checks `America/New_York` exchange status via `pandas-market-calendars` so provisional intraday Yahoo bars do not settle outcomes prematurely, retrains every configured `retrain_sessions` (default `21`), and appends forecasts/outcomes to `forward_ledger.jsonl`.

### Key Loopback API & Streaming Endpoints ([`src/srp/live/server.py`](src/srp/live/server.py))

* **Lifecycle & Replay**: `GET /api/health`, `GET /api/runs`, `POST /api/runs/start`, `POST /api/runs/{run_id}/cancel`, `GET /api/runs/{run_id}/state`, `GET /api/runs/{run_id}/events`
* **Streaming**: `WS /ws/events?run_id=...` and `GET /sse/events?run_id=...` (snapshot + delta recovery with heartbeat/keepalive)
* **Artifacts & Diagnostics**: `/prices`, `/features`, `/predictions`, `/backtest`, `/monte-carlo`, `/sensitivity`, `/model-race`, `/analysis`, `/feature-importance`, `/artifacts/{path}`, `GET /api/learn/{note}`
* **Paper Observer**: `GET /api/market/state`, `POST /api/market/start`, `POST /api/market/stop`, `GET /api/market/ledger`

---

## 🔄 CI/CD & Quality Gates

Defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) across Python `3.11` & `3.14` and Node `24`:

```powershell
# Python quality & type gates
uv run ruff check src tests          # All checks passed!
uv run mypy src/srp                  # Success: no issues found in 53 source files
uv run pytest -q                     # 58 passed, 1 skipped (optional torch LSTM)
uv run srp types --check             # Generated TypeScript event types are current

# Frontend build, unit tests & Playwright E2E
cd web
npm ci
npm run build                        # tsc -b && vite build
npm run test                         # Vitest: 2 passed (fastSeries LTTB tests)
npx playwright install --with-deps chromium
npm run e2e                          # Live Lab mount + saved-run verification
```

---

## 📚 Project Structure & Learning Curriculum

The repository includes a 17-document quantitative research curriculum in [`docs/learn/`](docs/learn/00_START_HERE.md) alongside the architectural plan in [`docs/PLAN.md`](docs/PLAN.md):

| Module / Directory | Contents |
| :--- | :--- |
| [`src/srp/`](src/srp/) | Core package: `cli.py`, `config.py`, `pipeline.py`, `data/`, `features/`, `models/`, `validation/`, `backtest/`, `montecarlo/`, `events/`, `live/`, `reporting/`, `app/` |
| [`web/`](web/) | React 19 + Vite + Tailwind + Zustand + Plotly/uPlot Live Lab client, Vitest unit tests, Playwright E2E suite |
| [`tests/`](tests/) | 10 Python test suites covering data, features/leakage, models/validation, backtest, Monte Carlo, events, live server, market observer, config, and pipeline |
| [`configs/`](configs/) | Validated YAML presets (`default.yaml`, `rf_walkforward.yaml`, `lstm_walkforward.yaml`) |
| [`docs/PLAN.md`](docs/PLAN.md) | 9-phase architecture & build status record |
| [`docs/learn/`](docs/learn/00_START_HERE.md) | [`01_finance_basics.md`](docs/learn/01_finance_basics.md) • [`02_data_layer.md`](docs/learn/02_data_layer.md) • [`03_features.md`](docs/learn/03_features.md) • [`04_leakage_and_lookahead.md`](docs/learn/04_leakage_and_lookahead.md) • [`05_models.md`](docs/learn/05_models.md) • [`06_walk_forward_validation.md`](docs/learn/06_walk_forward_validation.md) • [`07_signals_and_backtesting.md`](docs/learn/07_signals_and_backtesting.md) • [`08_performance_metrics.md`](docs/learn/08_performance_metrics.md) • [`09_monte_carlo.md`](docs/learn/09_monte_carlo.md) • [`10_significance.md`](docs/learn/10_significance.md) • [`11_engineering_practices.md`](docs/learn/11_engineering_practices.md) • [`12_RESULTS_EXPLAINED.md`](docs/learn/12_RESULTS_EXPLAINED.md) • [`13_visualization.md`](docs/learn/13_visualization.md) • [`FORMULAS.md`](docs/learn/FORMULAS.md) • [`GLOSSARY.md`](docs/learn/GLOSSARY.md) • [`BUILD_LOG.md`](docs/learn/BUILD_LOG.md) |

---

## ⚠️ Known Limits & Research Disclaimer

* **Not Investment Advice**: All metrics, equity curves, and bootstrap bands describe historical simulations under modeled assumptions and do not predict or guarantee future returns.
* **Data Provenance**: Yahoo Finance adjusted history can be revised retroactively and does not represent a survivorship-free, point-in-time security universe. `^VIX` is context-only and never traded.
* **Bootstrap & Significance Caveats**: The block-bootstrap wealth fan illustrates dependence-preserving resampling uncertainty of the observed sample—not a forecast cone for future prices.
