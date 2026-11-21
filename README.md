# Stock Return Predictor

A reproducible research framework for adjusted market data, leak-aware return features, chronological model validation, cost-aware portfolio simulation, and statistical uncertainty analysis. It includes a local Live Lab for run telemetry and a daily paper-only market observer. It is a research tool, not investment advice or a promise of future returns.

## What is included

- Yahoo Finance adjusted daily data with a validated Parquet cache and persisted quality findings.
- Backward-looking features and next-session targets, chronological walk-forward fits, and baseline, Ridge, Random Forest, optional LightGBM, and optional LSTM models.
- Cost-aware backtests, benchmark comparisons, stationary and circular block bootstrap, circular-shift null tests, Sharpe inference, and sensitivity grids.
- Reproducible run directories with resolved configuration, data fingerprints, append-only events, predictions, metrics, plots, and Markdown/HTML reports.
- A local React Live Lab with 11 linked research panels, saved-run replay, run comparison, and a paper observer that records forecasts and later outcomes without brokerage or order submission.

## Quick start

Requires Python 3.11–3.14, [uv](https://docs.astral.sh/uv/), and Node.js 24+ only if rebuilding or testing the web client.

```powershell
uv sync --extra dev
uv run srp config-check --config configs/default.yaml
uv run srp run --config configs/default.yaml
uv run srp live --runs-dir runs
```

`srp run` downloads or reuses adjusted daily bars, executes the configured experiment and writes a new run under `runs/`. It can take several minutes with the default walk-forward and inference settings. The Live Lab is served on `http://127.0.0.1:8765`; it binds to loopback only. Its paper observer polls daily market data, waits for session close before forecasting or resolving outcomes, and has no order interface.

To stream a new run into the Live Lab, use `uv run srp run-all --live`. To run the Streamlit interface, use `uv run streamlit run src/srp/app/streamlit_app.py`. Install the optional estimators explicitly with `uv sync --extra dev --extra lightgbm` and/or `uv sync --extra dev --extra lstm`.

The React client can be rebuilt from `web/` with `npm ci` followed by `npm run build`. Python and browser tests are documented in the project configuration and CI workflow.

## Example completed run

The saved real-data run `3f0c0c320b84` covers adjusted daily data from 2012-01-03 through 2026-11-20 for SPY, QQQ, AAPL, MSFT, JPM, and XOM; VIX is context only. It produced 2,282 one-session out-of-sample observations through 2026-11-19. Its six-asset portfolio recorded 96.3% cumulative return, 7.73% CAGR, 0.55 Sharpe, and -18.5% maximum drawdown in this historical simulation. A stationary block-bootstrap 95% interval for Sharpe was 0.08–1.08; the deflated Sharpe ratio was 0.52 after accounting for 11 trials. The forest did not beat the training-mean baseline in the aligned SPY model race, and none of the per-asset circular-shift tests had an unadjusted p-value below 0.05.

These results do not establish a predictive edge or future performance. Forecast errors were close to the zero-return baseline, market data can be revised, the universe is not survivorship-free, and modeled transaction costs and strategy choices remain assumptions. See the [full results interpretation](docs/learn/12_RESULTS_EXPLAINED.md) and the saved [run report](runs/20261121T004516Z_3f0c0c320b84/report/report.md).

![Live Lab displaying the completed run](docs/evidence/live-lab-real-run.png)

The run directory is intentionally excluded from Git; reproduce it locally with the configured command above. Its report, resolved configuration, manifest, quality report, event stream, and tabular outputs are kept together under `runs/`.

## Learning notes and project plan

The [`docs/learn/`](docs/learn/00_START_HERE.md) notes explain the models and implementation decisions, including the completed run interpretation. [`docs/PLAN.md`](docs/PLAN.md) records the implemented architecture and phase status. The build log captures defects found and the fixes made while building.
