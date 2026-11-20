# Performance metrics

### CAGR and annualized returns
**One-line definition:** CAGR is the constant compounded annual rate matching the observed terminal wealth; arithmetic annual return scales the daily average.
**Why it matters here:** A portfolio can have the same average daily return as another but different terminal wealth because compounding depends on the return path.
**How it works:** The engine compounds daily net returns into equity. CAGR raises terminal equity to the annualization period divided by sample length; annualized return is mean daily return times trading days.
**Tiny example:** The executed three-return test [10%, -10%, 10%] compounds to 1.089, a total return of 8.9%.
**In our code:** `src/srp/backtest/metrics.py::compute_performance_metrics`
**Common mistake:** Multiplying the daily mean by 252 and calling it CAGR.
**Quick check:** Does CAGR use terminal compounded wealth?
Yes.

### Volatility, Sharpe, and Sortino
**One-line definition:** Volatility measures return dispersion; Sharpe scales excess return by total volatility; Sortino scales by downside deviation.
**Why it matters here:** Average return alone hides how variable and downside-heavy a strategy's path may be.
**How it works:** Sample daily standard deviation is annualized by √252. Sharpe divides mean excess return by standard deviation. Sortino uses root mean square of negative excess returns and counts nonnegative days as zero downside.
**Tiny example:** In the test series [10%, -10%, 10%], the sample standard deviation and mean feed the tested one-period Sharpe formula.
**In our code:** `src/srp/backtest/metrics.py::compute_performance_metrics`
**Common mistake:** Comparing annualized Sharpe values calculated with different periods per year.
**Quick check:** Which risk term does Sortino ignore?
Upside volatility.

### Calmar and maximum drawdown
**One-line definition:** Maximum drawdown is the largest fall from a prior equity high; Calmar divides CAGR by the absolute drawdown.
**Why it matters here:** A strategy can finish positive after a fall that would have forced an investor to stop holding it.
**How it works:** The equity curve is divided by its running maximum. The lowest resulting percentage is max drawdown; duration counts the longest consecutive run below a prior high. Calmar is undefined when no drawdown occurs.
**Tiny example:** The executed [10%, -10%, 10%] test falls from 1.10 to 0.99, so max drawdown is -10% and the drawdown lasts 2 observations.
**In our code:** `src/srp/backtest/metrics.py::_max_drawdown_duration`
**Common mistake:** Measuring a drawdown from the starting balance instead of the prior peak.
**Quick check:** Does a recovered equity high end the drawdown duration?
Yes.

### Hit rate, profit factor, and average trade-day returns
**One-line definition:** Hit rate is the share of positive days; profit factor compares total gains with total losses; average win/loss summarize their sizes.
**Why it matters here:** Two strategies with the same Sharpe may win at different frequencies and depend on different payoff sizes.
**How it works:** A zero net-return day is not a win. Profit factor is sum of positive returns divided by absolute sum of negative returns. Average win and loss are conditional means; a missing side is reported as null.
**Tiny example:** The executed three-return test has 2 positive days out of 3 and gross wins twice the gross losses, for hit rate 2/3 and profit factor 2.
**In our code:** `src/srp/backtest/metrics.py::compute_performance_metrics`
**Common mistake:** Interpreting high hit rate as profitability without considering loss magnitude.
**Quick check:** Can a low hit-rate strategy still have positive profit factor?
Yes, if its wins are sufficiently larger.

### Turnover and exposure
**One-line definition:** Turnover measures position changes; exposure measures the average absolute position held.
**Why it matters here:** A high-return strategy may rely on rapid trading or leverage that materially changes feasibility.
**How it works:** Turnover sums absolute position changes, starting from flat. Average exposure is the mean absolute position, so long and short leverage both count. The daily ledger retains both series beside gross and net returns.
**Tiny example:** The executed cost test's positions [1, -1, 0] have total turnover 4 and average absolute exposure 2/3.
**In our code:** `src/srp/backtest/metrics.py::compute_performance_metrics`
**Common mistake:** Reporting only the number of trades and hiding position size.
**Quick check:** Does a -1 short count as exposure 1?
Yes.

### Skew, kurtosis, tail ratio, and VaR/CVaR
**One-line definition:** These metrics describe return asymmetry, tail thickness, relative tail sizes, and losses beyond a quantile.
**Why it matters here:** A few extreme days can dominate a strategy even when average volatility looks modest.
**How it works:** Skew and excess kurtosis summarize sample shape. Tail ratio divides the absolute 95th percentile by the absolute 5th percentile. VaR95 is negative 5th-percentile return expressed as a positive loss; CVaR95 is the average loss on observations at or below that cutoff.
**Tiny example:** The executed three-return test gets a 5th-percentile return of -8%, hence VaR95 is 8%; the worst-tail observation is -10%, so CVaR95 is 10%.
**In our code:** `src/srp/backtest/metrics.py::compute_performance_metrics`
**Common mistake:** Treating historical VaR as the maximum possible loss.
**Quick check:** Does CVaR average the tail beyond the VaR cutoff?
Yes.

### Alpha and beta
**One-line definition:** Beta measures sensitivity to benchmark returns; alpha is the annualized mean residual after that exposure.
**Why it matters here:** A strategy can appear profitable only because it held broad-market risk.
**How it works:** The metric aligns strategy and benchmark daily returns, estimates beta from covariance divided by benchmark variance, then annualizes the mean residual. It reports null if the benchmark has no variance.
**Tiny example:** In the executed test, strategy returns [2%, 1%, 3%] are exactly benchmark [1%, 0%, 2%] plus 1% each day, giving beta 1 and annualized alpha 252×1%.
**In our code:** `src/srp/backtest/metrics.py::compute_performance_metrics`
**Common mistake:** Calling annualized raw return alpha without adjusting for benchmark exposure.
**Quick check:** What does beta near 1 indicate here?
The strategy moved about one-for-one with the benchmark in the sample.

### IC, directional accuracy, and OOS R-squared
**One-line definition:** IC measures rank association of forecasts with returns; directional accuracy scores signs; OOS R² compares forecast error with a historical-mean benchmark.
**Why it matters here:** These metrics ask whether the predictor adds information beyond the backtest's chosen sizing rule.
**How it works:** IC is Spearman correlation on OOS pairs. A one-sided binomial test checks whether the count of correct directions exceeds a 50% null. Campbell-Thompson OOS R² compares error with the mean of all return labels already realized before each prediction date; this is an expanding historical-mean benchmark.
**Tiny example:** The executed four-pair metric test has 3 directionally correct predictions out of 4, giving accuracy 75% and a binomial test against 50%.
**In our code:** `src/srp/validation/metrics.py::prediction_metrics`
**Common mistake:** Calculating IC on training predictions and presenting it as forecast quality.
**Quick check:** Do these statistics include training rows?
No. They consume the supplied OOS prediction rows.
