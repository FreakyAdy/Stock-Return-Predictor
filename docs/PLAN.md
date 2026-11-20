# Build plan

## Architecture

The package will keep data acquisition, feature construction, model fitting, validation, portfolio accounting, statistical evaluation, and reporting in separate modules under `src/srp/`. Pydantic configuration is the shared contract for the CLI, Streamlit app, and end-to-end runner. Pandas DataFrames carry dated observations; features at close t map explicitly to the close-to-close return ending at t+1. Each run stores its resolved configuration, input fingerprint, predictions, metrics, plots, and report under a unique `runs/` directory.

## Modules and data flow

1. **Configuration and data** (`config.py`, `data/*`): validate YAML, fetch adjusted daily bars with explicit yfinance arguments, cache parquet plus metadata, and report data quality issues.
2. **Features and targets** (`features/*`): compute backward-looking stationary features and next-session return/classification targets; join market context by date without filling from the future.
3. **Models and validation** (`models/*`, `validation/*`): provide baselines, linear and tree estimators, optional LightGBM, and an LSTM; produce chronological OOS predictions using walk-forward folds with a purge gap and training-only preprocessing.
4. **Portfolio and statistics** (`backtest/*`, `montecarlo/*`): map predictions to positions, account for turnover and costs, calculate benchmark-relative metrics, bootstrap dependent returns, test null signals, and correct Sharpe inference for multiple trials.
5. **Outputs and interfaces** (`reporting/*`, `cli.py`, `app/*`): persist reproducible artifacts, render a self-contained report and figures, and expose the same library runner via CLI and Streamlit.
6. **Quality and learning** (`tests/`, `docs/learn/`): test numerical identities, chronology and leakage, integration behavior, and docs references; write notes alongside the completed phases.

## Build phases and commits

1. Repository foundation: packaging, pinned dependencies, configs, validated schemas, logging, plan and learning-note scaffolding.
2. Data layer: downloader, parquet cache, validation, universe handling, and data notes/tests.
3. Feature layer: all configured feature families, targets, fold-local transforms, and leakage tests/notes.
4. Models and chronological validation: baseline, linear, forest, optional GBM, LSTM, metrics, nested tuning, and learning notes.
5. Backtesting: signal sizing, timing, costs, benchmarks, metrics, and notes/tests.
6. Monte Carlo and inference: dependent bootstrap, paired comparison, permutation, path fan, PSR/DSR, sensitivity, and notes/tests.
7. Reporting and interfaces: run manager, figures, HTML/Markdown report, CLI, Streamlit learn page, Docker, CI, and docs tests.
8. Real-data run: execute the configured end-to-end pipeline, inspect artifacts, write results into README and `12_RESULTS_EXPLAINED.md`, then run quality checks and commit final evidence.

Each phase will be committed after its implementation and checks. The learning log records decisions and actual defects as they occur.

## Main risks and controls

- Yahoo data availability, API rate limits, and terms can prevent a fresh run; the downloader will retry and report the failure clearly, and the real-data evidence will never be fabricated.
- A wide ticker universe can create survivorship and missing-calendar biases; these limits will be surfaced, dates aligned explicitly, and no dead tickers silently omitted.
- Daily return labels overlap the feature timestamp; target shifts, train/test purge gaps, and perturbation tests will verify chronology.
- Financial return distributions are dependent and heavy-tailed; block bootstrap and paired null tests are preferred to IID-only claims, with multiple-testing correction.
- Ten thousand resamples and LSTM folds can be expensive; sample count and model settings stay configurable while defaults meet the requested standard.
- Exact numerical determinism can vary by device and library; seeds, software versions, config hashes, and Git revision will be recorded.
- The machine has Python 3.14.3, pandas 3.0.2, scikit-learn 1.9.0, PyTorch 2.10.0+cu126, and no installed yfinance. Current official docs confirm the explicit `auto_adjust` and `multi_level_index` download options, pandas 3.0 behavior, scikit-learn 1.9 API, and the PyTorch LSTM sequence interface. The project will pin verified compatible package releases.
