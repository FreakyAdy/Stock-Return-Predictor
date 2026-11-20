"""Hand-calculated signal, execution, cost, and performance checks."""

import numpy as np
import pandas as pd
import pytest

from srp.backtest.costs import transaction_costs
from srp.backtest.engine import equal_weight_portfolio, run_backtest
from srp.backtest.metrics import compute_performance_metrics
from srp.backtest.signals import prediction_to_position
from srp.config import BacktestConfig


def test_signal_rules_map_predictions_and_size_positions() -> None:
    index = pd.date_range("2025-01-01", periods=4)
    predictions = pd.Series([0.01, -0.01, 0.001, 0.02], index=index)
    pd.testing.assert_series_equal(
        prediction_to_position(predictions),
        pd.Series([1.0, -1.0, 1.0, 1.0], index=index),
    )
    assert prediction_to_position(predictions, rule="threshold", threshold=0.005).tolist() == [
        1,
        -1,
        0,
        1,
    ]
    assert prediction_to_position(predictions, rule="long_only", threshold=0.005).tolist() == [
        1,
        0,
        0,
        1,
    ]
    probabilities = pd.Series([0.75, 0.25, 0.5, 1.0], index=index)
    assert prediction_to_position(
        predictions, rule="probability", probabilities_up=probabilities
    ).tolist() == [0.5, -0.5, 0, 1]
    volatility = pd.Series([0.01] * 4, index=index)
    target = prediction_to_position(
        predictions,
        rule="volatility_target",
        daily_volatility=volatility,
        target_annual_volatility=0.10,
        leverage_cap=2,
    )
    assert target.iloc[0] == pytest.approx(0.10 / (0.01 * np.sqrt(252)))
    assert target.iloc[1] == -target.iloc[0]


def test_cost_components_are_nonnegative_and_apply_to_turnover() -> None:
    positions = pd.Series([1.0, -1.0, 0.0], index=pd.date_range("2025-01-01", periods=3))
    config = BacktestConfig(commission_bps=2, slippage_bps=1, borrow_annual_rate=0.03)
    costs = transaction_costs(positions, config)
    assert costs["turnover"].tolist() == [1, 2, 1]
    assert costs["commission"].tolist() == pytest.approx([0.0002, 0.0004, 0.0002])
    assert costs["slippage"].tolist() == pytest.approx([0.0001, 0.0002, 0.0001])
    assert costs.loc[positions.index[1], "borrow"] == pytest.approx(0.03 / 252)
    assert (costs.drop(columns="turnover") >= 0).all().all()


def test_close_signal_earns_correct_next_period_return_without_extra_shift() -> None:
    dates = pd.date_range("2025-01-01", periods=2)
    predictions = pd.Series([1.0, -1.0], index=dates)
    next_close_returns = pd.Series([0.10, -0.10], index=dates)
    result = run_backtest(
        predictions,
        next_close_returns,
        BacktestConfig(commission_bps=0, slippage_bps=0, borrow_annual_rate=0),
    )
    assert result.daily["position"].tolist() == [1, -1]
    assert result.daily["gross_return"].tolist() == pytest.approx([0.10, 0.10])
    assert result.daily["equity_curve"].iloc[-1] == pytest.approx(1.21)


def test_next_open_mode_uses_open_to_close_return_aligned_to_signal_date() -> None:
    dates = pd.date_range("2025-01-01", periods=2)
    predictions = pd.Series([1.0, -1.0], index=dates)
    close_returns = pd.Series([0.10, -0.10], index=dates)
    open_returns = pd.Series([0.02, 0.03], index=dates)
    result = run_backtest(
        predictions,
        close_returns,
        BacktestConfig(timing="next_open", commission_bps=0, slippage_bps=0, borrow_annual_rate=0),
        next_open_returns=open_returns,
    )
    assert result.daily["gross_return"].tolist() == pytest.approx([0.02, -0.03])


def test_flat_positions_have_zero_gross_return_and_cost() -> None:
    dates = pd.date_range("2025-01-01", periods=3)
    result = run_backtest(
        pd.Series([0.0, 0.0, 0.0], index=dates),
        pd.Series([0.01, -0.02, 0.03], index=dates),
        BacktestConfig(),
    )
    assert result.daily["gross_return"].eq(0).all()
    assert result.daily["cost_total"].eq(0).all()
    assert result.daily["equity_curve"].eq(1).all()


def test_equity_curve_is_cumulative_product_and_trade_log_tracks_flips() -> None:
    dates = pd.date_range("2025-01-01", periods=3)
    result = run_backtest(
        pd.Series([1.0, -1.0, 0.0], index=dates),
        pd.Series([0.01, 0.02, 0.03], index=dates),
        BacktestConfig(commission_bps=0, slippage_bps=0, borrow_annual_rate=0),
    )
    expected = (1 + result.daily["net_return"]).cumprod()
    pd.testing.assert_series_equal(result.daily["equity_curve"], expected, check_names=False)
    assert result.trade_log["action"].tolist() == ["open", "close", "open", "close"]


def test_performance_metrics_match_hand_calculated_values() -> None:
    returns = pd.Series([0.1, -0.1, 0.1])
    positions = pd.Series([1.0, -1.0, 0.0])
    turnover = pd.Series([1.0, 2.0, 1.0])
    metrics = compute_performance_metrics(
        returns,
        positions=positions,
        turnover=turnover,
        annualization=1,
    )
    assert metrics["total_return"] == pytest.approx(0.089)
    assert metrics["cagr"] == pytest.approx(1.089 ** (1 / 3) - 1)
    assert metrics["annualized_return"] == pytest.approx(1 / 30)
    assert metrics["max_drawdown"] == pytest.approx(-0.1)
    assert metrics["max_drawdown_duration"] == 2
    assert metrics["hit_rate"] == pytest.approx(2 / 3)
    assert metrics["profit_factor"] == pytest.approx(2.0)
    assert metrics["average_win"] == pytest.approx(0.1)
    assert metrics["average_loss"] == pytest.approx(-0.1)
    assert metrics["var_95"] == pytest.approx(0.08)
    assert metrics["cvar_95"] == pytest.approx(0.1)
    assert metrics["tail_ratio_95_5"] == pytest.approx(1.25)
    assert metrics["sharpe"] == pytest.approx(returns.mean() / returns.std(ddof=1))
    downside_deviation = np.sqrt((0.1**2) / 3)
    assert metrics["sortino"] == pytest.approx(returns.mean() / downside_deviation)
    assert metrics["calmar"] == pytest.approx((1.089 ** (1 / 3) - 1) / 0.1)
    assert metrics["annualized_volatility"] == pytest.approx(returns.std(ddof=1))
    assert metrics["turnover"] == pytest.approx(4.0)
    assert metrics["average_exposure"] == pytest.approx(2 / 3)
    assert metrics["skew"] == pytest.approx(-1.7320508075688772)
    assert metrics["excess_kurtosis"] is None


def test_excess_kurtosis_for_symmetric_four_point_series() -> None:
    metrics = compute_performance_metrics(pd.Series([0.1, -0.1, 0.1, -0.1]), annualization=1)
    assert metrics["excess_kurtosis"] == pytest.approx(-6.0)


def test_beta_alpha_and_equal_weight_portfolio() -> None:
    index = pd.date_range("2025-01-01", periods=3)
    benchmark = pd.Series([0.01, 0.0, 0.02], index=index)
    strategy = pd.Series([0.02, 0.01, 0.03], index=index)
    metrics = compute_performance_metrics(strategy, benchmark_returns=benchmark, annualization=252)
    assert metrics["beta_vs_benchmark"] == pytest.approx(1.0)
    assert metrics["alpha_annualized_vs_benchmark"] == pytest.approx(0.01 * 252)
    config = BacktestConfig(commission_bps=0, slippage_bps=0, borrow_annual_rate=0)
    first = run_backtest(pd.Series(1.0, index=index), benchmark, config)
    second = run_backtest(pd.Series(1.0, index=index), strategy, config)
    portfolio = equal_weight_portfolio({"A": first, "B": second})
    assert portfolio.daily["gross_return"].tolist() == pytest.approx([0.015, 0.005, 0.025])
