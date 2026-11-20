# Stock Return Predictor

A research framework for adjusted market data, leak-aware return features, chronological model validation, cost-aware portfolio simulation, and uncertainty analysis. It is not a trading recommendation or a promise of future returns.

## Development status

The repository is being built in committed phases. The data, features, models, walk-forward validation, backtesting, dependence-aware Monte Carlo, run artifacts, report, and CLI are implemented. Streamlit and the React Live Lab are still under construction. No full configured market run has been completed yet, so this README does not claim predictive performance.

## Setup

```powershell
uv sync --extra dev
uv run pytest
uv run srp config-check --config configs/default.yaml
uv run srp run --config configs/default.yaml
```

The optional neural model extra is installed with `uv sync --extra dev --extra lstm`; LightGBM is `--extra lightgbm`. The default configuration is [`configs/default.yaml`](configs/default.yaml). Each run creates a unique directory under `runs/` with resolved configuration, data fingerprints, OOS predictions, daily ledgers, metrics, figures, a report, and `events.jsonl`. Run outputs are excluded from Git except for the directory placeholder.

## Learning notes

The [`docs/learn/`](docs/learn/00_START_HERE.md) directory explains each module and records build decisions. [`docs/PLAN.md`](docs/PLAN.md) tracks the architecture and remaining phases.
