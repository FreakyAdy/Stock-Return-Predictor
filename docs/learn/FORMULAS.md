# Formula sheet

Symbols: P is price, r is return, t is the date index, n is sample count, and θ is a signal threshold. Further formulas are added as each module is completed.

- Simple return: r(t) = P(t) / P(t-1) - 1.
- Log return: r(t) = ln(P(t) / P(t-1)).
- Next-session target: y(t) = ln(P(t+1) / P(t)); features at t use no later observations.
- Long/short sign position: position(t) = sign(prediction(t)).
- Probability-scaled position: position(t) = 2 × probability(up at t) - 1.
- Volatility-targeted scale: target annual volatility / (trailing daily volatility × √252), capped at maximum leverage.
- Turnover: turnover(t) = |position(t) - position(t-1)|, with position(0) = 0.
- Commission: commission(t) = turnover(t) × commission basis points / 10,000.
- Slippage: slippage(t) = turnover(t) × slippage basis points / 10,000.
- Short borrow: borrow(t) = |min(position(t), 0)| × annual borrow rate / 252.
- Leverage financing: financing(t) = max(|position(t)| - 1, 0) × annual financing rate / 252.
- Gross strategy return: gross(t) = position(t) × realized return(t).
- Net strategy return: net(t) = gross(t) - commission(t) - slippage(t) - borrow(t) - financing(t).
- Equity curve: equity(t) = product through t of (1 + net return).
- Drawdown: drawdown(t) = equity(t) / maximum equity through t - 1.
- Total return: total return = final equity - 1.
- CAGR: CAGR = final equity^(252 / observation count) - 1.
- Annualized arithmetic return: mean daily return × 252.
- Annualized volatility: sample standard deviation of daily returns × √252.
- Sharpe: mean daily excess return / sample daily standard deviation × √252.
- Sortino: mean daily excess return / root mean square of negative excess return × √252.
- Calmar: CAGR / absolute maximum drawdown.
- Hit rate: count of positive returns / observation count.
- Profit factor: sum of positive returns / absolute sum of negative returns.
- Value at Risk 95%: negative of the fifth-percentile return.
- Conditional Value at Risk 95%: negative mean return at or below the fifth-percentile cutoff.
- Beta: covariance(strategy, benchmark) / variance(benchmark).
- Annualized alpha: (mean strategy return - beta × mean benchmark return) × 252.
- Campbell-Thompson OOS R-squared: 1 - sum((realized - model forecast)^2) / sum((realized - historical-mean forecast)^2).
