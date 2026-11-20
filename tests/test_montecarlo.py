import numpy as np
import pandas as pd

from srp.backtest.engine import run_backtest
from srp.config import BacktestConfig
from srp.montecarlo.bootstrap import confidence_intervals, optimal_block_lengths, run_bootstrap
from srp.montecarlo.permutation import circular_shift_test
from srp.montecarlo.sensitivity import sensitivity_grid
from srp.montecarlo.significance import deflated_sharpe, minimum_track_record_length


def _returns(size: int = 120) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(71)
    index = pd.bdate_range("2024-01-01", periods=size)
    benchmark = pd.Series(rng.normal(0.0003, 0.01, size), index=index)
    strategy = pd.Series(0.0002 + 0.2 * benchmark + rng.normal(0, 0.008, size), index=index)
    return strategy, benchmark


def test_auto_block_length_and_paired_bootstrap_are_reproducible() -> None:
    strategy, benchmark = _returns()
    stationary, circular = optimal_block_lengths(strategy.to_numpy())
    assert 1 <= stationary <= len(strategy)
    assert 1 <= circular <= len(strategy)
    first = run_bootstrap(strategy, benchmark, resamples=200, seed=14, batch_size=32)
    second = run_bootstrap(strategy, benchmark, resamples=200, seed=14, batch_size=32)
    pd.testing.assert_frame_equal(first.stationary_metrics, second.stationary_metrics)
    pd.testing.assert_frame_equal(first.circular_metrics, second.circular_metrics)
    pd.testing.assert_frame_equal(first.fan_chart, second.fan_chart)
    assert first.paired_differences.shape == (200, 2)
    assert first.fan_chart.shape == (len(strategy), 5)
    intervals = confidence_intervals(first)
    assert set(intervals.columns) == {"lower", "median", "upper"}
    assert intervals.loc["total_return", "lower"] <= intervals.loc["total_return", "upper"]


def test_bootstrap_rejects_unpaired_or_too_short_samples() -> None:
    strategy, benchmark = _returns(20)
    with np.testing.assert_raises(ValueError):
        run_bootstrap(strategy, benchmark.set_axis(pd.bdate_range("2025-01-01", periods=20)))
    with np.testing.assert_raises(ValueError):
        optimal_block_lengths(np.ones(19))


def test_sharpe_inference_deflates_more_trials_and_reports_track_length() -> None:
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.002, 0.01, 500))
    one_trial = deflated_sharpe(returns, trials=1)
    many_trials = deflated_sharpe(returns, trials=100)
    assert many_trials["expected_max_null_sharpe"] > one_trial["expected_max_null_sharpe"]
    assert many_trials["deflated_sharpe_ratio"] <= one_trial["deflated_sharpe_ratio"]
    assert np.isfinite(minimum_track_record_length(returns))
    assert np.isinf(minimum_track_record_length(returns, benchmark_sharpe=1.0))


def test_circular_shift_test_is_seeded_and_uses_costs() -> None:
    strategy, benchmark = _returns()
    del benchmark
    positions = pd.Series(np.sign(strategy.to_numpy()), index=strategy.index)
    realized = strategy.copy()
    config = BacktestConfig(signal="sign", commission_bps=4.0, slippage_bps=2.0)
    observed = run_backtest(positions, realized, config).metrics["sharpe"]
    first = circular_shift_test(positions, realized, config, resamples=200, seed=8)
    second = circular_shift_test(positions, realized, config, resamples=200, seed=8)
    assert np.isclose(first.observed_sharpe, observed)
    assert first.p_value == second.p_value
    assert np.array_equal(first.shifts, second.shifts)
    assert 0 < first.p_value <= 1


def test_sensitivity_grid_reuses_only_provided_walk_forward_predictions() -> None:
    strategy, benchmark = _returns()
    prediction = pd.Series(np.sign(strategy.to_numpy()) * 0.002, index=strategy.index)
    grid = sensitivity_grid(
        {5: prediction, 21: prediction},
        strategy,
        benchmark,
        BacktestConfig(),
        costs_bps=[0.0, 5.0],
        thresholds=[0.0, 0.001],
    )
    assert len(grid) == 8
    assert set(grid["refit_frequency"]) == {5, 21}
    assert (
        grid.loc[grid.total_cost_bps == 5.0, "total_return"].max()
        <= grid.loc[grid.total_cost_bps == 0.0, "total_return"].max()
    )
