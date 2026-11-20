# Stock Return Predictor

A research framework for adjusted market data, leak-aware return features, chronological model validation, cost-aware portfolio simulation, and uncertainty analysis. It is not a trading recommendation or a promise of future returns.

## Development status

The repository is being built in committed phases. The data, features, models, walk-forward validation, backtesting, and Monte Carlo modules are implemented. The CLI, reporting pipeline, and Live Lab interface are still under construction; do not treat this README as a completed performance report yet.

## Setup

```powershell
uv sync --extra dev
uv run pytest
```

The default configuration is [`configs/default.yaml`](configs/default.yaml). Run artifacts are written below `runs/` and are excluded from Git except for the directory placeholder.

## Learning notes

The [`docs/learn/`](docs/learn/00_START_HERE.md) directory explains each module and records build decisions. [`docs/PLAN.md`](docs/PLAN.md) tracks the architecture and remaining phases.
