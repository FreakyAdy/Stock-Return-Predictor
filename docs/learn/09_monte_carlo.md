# Monte Carlo and path uncertainty

### Dependence-aware bootstrap
**One-line definition:** A time-series bootstrap resamples stretches of adjacent observations so serial dependence survives in synthetic paths.
**Why it matters here:** Daily returns can cluster in volatility and trend; drawing single days independently erases that structure and often makes uncertainty intervals too narrow.
**How it works:** The stationary bootstrap restarts at a random observation with probability 1/L on each step, giving geometrically distributed block lengths with expected length L. The circular bootstrap draws fixed-length blocks and wraps at the sample end. A corrected Politis–White plug-in rule estimates L from the return autocovariances; users can override it. Each sampled index sequence is applied to strategy and benchmark together, preserving their pairing. The implementation processes batches, retains complete metric distributions, and uses a 1,000-path reservoir for wealth fan quantiles.
**Tiny example:** With L=5, a stationary path continues to the next day about four times before drawing a new start; a circular path copies exactly five consecutive days before restarting.
**In our code:** `src/srp/montecarlo/bootstrap.py::run_bootstrap`
**Common mistake:** Reporting an interval from an IID bootstrap without checking whether daily returns are dependent.
**Quick check:** Do paired strategy and benchmark paths use the same sampled dates?
Yes.

### Bootstrap confidence intervals and fan charts
**One-line definition:** A bootstrap interval summarizes the range of a statistic across resampled paths; a fan chart summarizes wealth at each date across those paths.
**Why it matters here:** One historical equity curve hides how much its terminal outcome depends on the particular sequence of observed returns.
**How it works:** Every resampled path produces total return, CAGR, Sharpe, and maximum drawdown. Percentile bounds are calculated from that empirical distribution. The fan chart compounds each sampled return path and reports the 5th, 25th, 50th, 75th, and 95th percentiles by date. To limit memory use, fan quantiles use a fixed reservoir of up to 1,000 generated paths, while the metric distributions retain all requested resamples. These are historical resampling estimates, not guarantees that the future distribution is stationary.
**Tiny example:** If 10,000 stationary paths produce a 5th-to-95th percentile CAGR interval of -2% to 8%, the observed CAGR is shown beside that range; the interval is not a forecast promise.
**In our code:** `src/srp/montecarlo/bootstrap.py::confidence_intervals`
**Common mistake:** Treating a bootstrap percentile range as protection against regime changes absent from the sample.
**Quick check:** Does the fan chart display path dispersion at every date?
Yes.

### Paired benchmark comparisons
**One-line definition:** A paired bootstrap estimates strategy-minus-benchmark performance using identical resampled dates for both return series.
**Why it matters here:** Stocks and their benchmarks share market shocks; independently resampling them destroys that relationship and misstates the uncertainty of their difference.
**How it works:** For each bootstrap draw, the code creates one index path and applies it to strategy and benchmark returns. It then compounds both paths and stores the total-return difference. Stationary and circular versions are kept separately. The pairing asks whether the strategy outperformed on the same historical conditions, while the separate intervals still show each return stream's own risk. This comparison does not make a benchmark causal or guarantee the benchmark is investable at the modeled costs.
**Tiny example:** If the sampled strategy ends at 1.10 and its paired benchmark ends at 1.08, that draw contributes a 2 percentage-point terminal-wealth difference.
**In our code:** `src/srp/montecarlo/bootstrap.py::run_bootstrap`
**Common mistake:** Subtracting two independently estimated confidence intervals and treating the result as a paired test.
**Quick check:** Are strategy and benchmark sampled from matching indices?
Yes.
