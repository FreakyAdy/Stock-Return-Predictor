# 12 — Interpreting the completed real-data run

This note describes the saved run `3f0c0c320b84`. It reports what the configured historical simulation produced and what the evidence cannot establish. These are not forecasts or investment recommendations.

## Run scope and provenance

- Adjusted daily Yahoo Finance history: 2012-01-03 through 2026-11-20.
- Investable tickers: SPY, QQQ, AAPL, MSFT, JPM, and XOM. `^VIX` is a context series only; it is not forecast or traded.
- Random Forest regression; six configurations tried; 654 walk-forward model fits.
- 2,282 one-session out-of-sample observations, 2017-10-23 through 2026-11-19. The final observed close supplies the label for the preceding session, so no Nov 20 forecast is included.
- 10,000 bootstrap paths, 1,000 circular shifts per asset, and 60 sensitivity cells across refit cadences, costs, and thresholds.
- Seed 42 for the research run and seed 2026 for Monte Carlo. The manifest records Python/package versions, data fingerprints, config, platform, and source revision `7f85be5e6ff58b7d93417716c3bbf2e1132be102`.

Artifacts live under `runs/20261121T004516Z_3f0c0c320b84/`. Start the local dashboard with `uv run srp live --runs-dir runs` and select this run. The [Markdown report](../../runs/20261121T004516Z_3f0c0c320b84/report/report.md) and JSON summary sit beside the input fingerprints, quality report, model-race output, event stream, and daily ledgers.

## Portfolio simulation

| Measure | Result |
|---|---:|
| Cumulative return | 96.31% |
| CAGR | 7.73% |
| Annualized return | 8.67% |
| Annualized volatility | 15.68% |
| Net Sharpe | 0.55 |
| Sortino | 0.82 |
| Maximum drawdown | -18.54% |
| Hit rate | 52.63% |
| Annualized alpha vs configured benchmark | 1.23% |
| Beta vs configured benchmark | 0.52 |

This is a backtest under the saved position, timing, cost, and benchmark configuration. It is not a realized brokerage record. Historical adjusted prices, price availability, market impact, financing, and turnover assumptions may differ from what an investor could have obtained.

## Sampling uncertainty and selection

The stationary block-bootstrap percentile intervals were:

| Measure | 2.5% | Median | 97.5% |
|---|---:|---:|---:|
| Cumulative return | 0.61% | 95.72% | 291.68% |
| CAGR | 0.07% | 7.70% | 16.27% |
| Sharpe | 0.08 | 0.56 | 1.08 |
| Maximum drawdown | -39.28% | -22.78% | -14.51% |

The wealth fan resamples dependent blocks from observed returns. These intervals describe sensitivity to resampling this return history; they are not a probability distribution for future prices or a promise that future results will fall inside the bands.

The probabilistic Sharpe ratio was 0.954. The deflated Sharpe ratio was 0.523 using 11 trials and estimated trial dispersion. The estimated minimum track record length was 2,187 observations versus 2,282 observed. These statistics adjust assumptions around sample length and strategy selection; they do not confirm an enduring edge. The margin over the reported track-record threshold is small.

The per-asset circular-shift null tests each used 1,000 resamples. Their unadjusted p-values were SPY 0.758, QQQ 0.226, AAPL 0.090, MSFT 0.134, JPM 0.479, and XOM 0.796. None is below 0.05. These are per-asset tests; they are not a joint test of the full portfolio.

## Forecast quality

All rows below are held-out one-session observations. RMSE and the zero-return comparator are in log-return units. Information coefficient (IC) is Spearman rank correlation; OOS R² is relative to an expanding historical-mean (Campbell–Thompson) benchmark.

| Asset | IC | OOS R² | RMSE | Zero-return RMSE | Direction correct |
|---|---:|---:|---:|---:|---:|
| SPY | -0.0161 | -0.0032 | 0.011926 | 0.011914 | 51.9% |
| QQQ | 0.0050 | 0.0032 | 0.014971 | 0.015005 | 54.4% |
| AAPL | -0.0101 | 0.0004 | 0.018972 | 0.018995 | 51.8% |
| MSFT | 0.0271 | 0.0022 | 0.018205 | 0.018240 | 52.0% |
| JPM | -0.0115 | -0.0057 | 0.017845 | 0.017800 | 51.4% |
| XOM | -0.0058 | -0.0126 | 0.018835 | 0.018717 | 50.2% |

The out-of-sample R² values are near zero, several are negative, and most RMSE values are close to the zero-return baseline. Directional accuracy alone is not evidence of a profitable strategy: it ignores payoff size, turnover, and transaction costs.

The shared-date SPY model race also cautions against attributing the simulated portfolio result to Random Forest forecasting. The forest's race result was 2.1% CAGR and 0.21 Sharpe; the training-mean baseline was 13.3% CAGR and 0.76 Sharpe on those same dates. These comparisons are historical and are themselves subject to model and strategy selection.

LightGBM and LSTM were implemented as optional estimators but not installed for this run; both are listed as unavailable in `model_race_unavailable.json`. The executed comparison contains Random Forest, zero, training-mean, momentum, and Ridge.

## Data quality and remaining limits

The cached histories initially contained two all-empty OHLCV placeholder rows on each of the six investable tickers. Validation removed those rows before feature construction and recorded the 12 warnings. It also retained 19 large daily-return warnings in VIX under the configured warning policy. The run has no data-quality errors. VIX remains context only.

Yahoo history can be revised and does not provide a survivorship-free, point-in-time universe. The six assets were selected rather than drawn from a historically complete security universe. One historical run cannot resolve regime change, market impact, operational risk, tax treatment, or selection bias. Treat the results as a reproducible engineering and statistical exercise, not as evidence suitable for deploying capital.

The [full Live Lab screenshot](../evidence/live-lab-real-run.png) was captured from the saved run. The paper observer screenshot shows its stopped, empty-ledger state; the capture did not create paper forecasts or submit orders.

![Saved run in the Live Lab](../evidence/live-lab-real-run.png)
