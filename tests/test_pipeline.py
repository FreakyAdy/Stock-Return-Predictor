"""End-to-end artifact contract on injected synthetic bars (no market network access)."""

import json

import numpy as np
import pandas as pd

from srp.config import (
    AppConfig,
    BacktestConfig,
    DataConfig,
    FeatureConfig,
    ModelConfig,
    MonteCarloConfig,
    ValidationConfig,
)
from srp.events.replay import iter_events
from srp.pipeline import execute_research
from srp.reporting.session import create_run_session


def _price_frame(seed: int, periods: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=periods)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, periods)))
    open_price = close * np.exp(rng.normal(0, 0.002, periods))
    return pd.DataFrame(
        {
            "Open": open_price,
            "High": np.maximum(open_price, close) * 1.005,
            "Low": np.minimum(open_price, close) * 0.995,
            "Close": close,
            "Volume": rng.integers(100_000, 1_000_000, periods),
        },
        index=dates,
    )


def test_pipeline_writes_reproducible_artifact_tree_and_events(tmp_path) -> None:
    config = AppConfig(
        data=DataConfig(
            tickers=["SPY", "AAPL", "^VIX"],
            benchmark="SPY",
            vix_ticker="^VIX",
            start_date="2023-01-03",
            min_history=300,
        ),
        features=FeatureConfig(warmup=60),
        validation=ValidationConfig(
            initial_train_size=100,
            test_size=20,
            refit_frequency=20,
            embargo=1,
        ),
        model=ModelConfig(name="zero"),
        backtest=BacktestConfig(),
        output_dir=tmp_path / "runs",
    )
    frames = {"SPY": _price_frame(10), "AAPL": _price_frame(11), "^VIX": _price_frame(12)}
    session = create_run_session(config.output_dir, run_id="integration")
    output = None
    try:
        output = execute_research(config, session, prices=frames, run_statistics=False)
        assert output.summary["model"] == "zero"
        assert output.summary["model_fits"] > 0
        assert (output.run_dir / "manifest.json").is_file()
        assert (output.run_dir / "predictions.parquet").is_file()
        assert (output.run_dir / "portfolio_metrics.json").is_file()
        assert (output.run_dir / "report" / "report.md").is_file()
        assert (output.run_dir / "figures" / "equity_curve.html").is_file()
        assert output.ticker_results["AAPL"].daily.index.is_monotonic_increasing
        assert output.predictions["AAPL"]["actual_return"].notna().all()
        json.loads((output.run_dir / "summary.json").read_text(encoding="utf-8"))
    finally:
        session.close({"run_id": session.run_id, "summary": output.summary if output else None})
    events = list(iter_events(output.run_dir / "events.jsonl"))
    assert events[0].type.value == "run_started"
    assert events[-1].type.value == "run_finished"
    assert (output.run_dir / "snapshots" / f"state_{len(events):012d}.json").is_file()


def test_full_statistics_pass_writes_bootstrap_null_and_sensitivity_outputs(tmp_path) -> None:
    config = AppConfig(
        data=DataConfig(
            tickers=["SPY", "^VIX"],
            benchmark="SPY",
            vix_ticker="^VIX",
            start_date="2023-01-03",
            min_history=300,
        ),
        features=FeatureConfig(warmup=60),
        validation=ValidationConfig(
            initial_train_size=100,
            test_size=20,
            refit_frequency=20,
            embargo=1,
        ),
        model=ModelConfig(name="momentum"),
        monte_carlo=MonteCarloConfig(
            n_resamples=100,
            permutation_resamples=100,
            sensitivity_costs_bps=[0.0, 5.0],
            sensitivity_thresholds=[0.0, 0.001],
            sensitivity_refit_frequencies=[20],
        ),
        output_dir=tmp_path / "runs",
    )
    session = create_run_session(config.output_dir, run_id="statistics")
    output = None
    try:
        output = execute_research(
            config,
            session,
            prices={"SPY": _price_frame(21), "^VIX": _price_frame(22)},
            run_statistics=True,
        )
        assert (output.run_dir / "monte_carlo" / "stationary_metrics.parquet").is_file()
        assert (output.run_dir / "monte_carlo" / "circular_metrics.parquet").is_file()
        assert (output.run_dir / "monte_carlo" / "paired_differences.parquet").is_file()
        assert (output.run_dir / "monte_carlo" / "wealth_fan.parquet").is_file()
        assert (output.run_dir / "monte_carlo" / "permutation_tests.json").is_file()
        assert (output.run_dir / "monte_carlo" / "sensitivity.csv").is_file()
        assert (output.run_dir / "model_race.csv").is_file()
        assert (output.run_dir / "model_race_metrics.json").is_file()
        assert output.summary["model_race_models"] >= 4
        assert output.summary["sensitivity_cells"] == 4
        assert "Sharpe inference" in (output.run_dir / "report" / "report.md").read_text()
    finally:
        session.close({"run_id": session.run_id, "summary": output.summary if output else None})
