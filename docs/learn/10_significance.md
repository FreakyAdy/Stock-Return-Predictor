# Statistical significance and robustness

### Sharpe inference
**One-line definition:** Probabilistic Sharpe inference estimates how likely an observed Sharpe exceeds a stated threshold, accounting for sample length, skew, and kurtosis.
**Why it matters here:** A large observed Sharpe from a short or non-normal return history can be weak evidence of repeatable skill.
**How it works:** The implementation computes a per-observation Sharpe and uses the Bailey–López de Prado sampling-variance adjustment with sample skewness and ordinary kurtosis. The Probabilistic Sharpe Ratio is the normal CDF of the adjusted z-statistic relative to a benchmark Sharpe. Deflated Sharpe Ratio evaluates that probability at an expected best null Sharpe based on the number of trials and their Sharpe dispersion. If observed dispersion across tried configurations is unavailable, the code uses a stated asymptotic estimate and marks that assumption. Daily observations require a daily Sharpe threshold; do not mix annualized and per-period units.
**Tiny example:** If an observed per-day Sharpe is below the expected maximum among 100 tested variants, the deflated probability falls relative to its single-trial probability.
**In our code:** `src/srp/montecarlo/significance.py::deflated_sharpe`
**Common mistake:** Reporting the best Sharpe after trying many settings as if it had been selected in advance.
**Quick check:** Does DSR increase its hurdle when the trial count increases?
Yes.

### Minimum track record length
**One-line definition:** Minimum track record length estimates the number of observations needed for an observed Sharpe to clear a chosen confidence threshold.
**Why it matters here:** A strategy can look promising while its backtest is too short to distinguish its performance from noise.
**How it works:** The PSR approximation is solved for sample count using the observed per-period Sharpe, benchmark Sharpe, return skewness, excess kurtosis, and requested confidence. The output is measured in the same observation periods as the input returns. If observed Sharpe does not exceed the benchmark, the required sample is infinite under this approximation. Serial dependence is not corrected inside this closed-form estimate; pair it with block bootstrap intervals and treat both as diagnostics rather than proof.
**Tiny example:** A strategy with observed daily Sharpe 0.02 may require substantially more daily observations than one with Sharpe 0.10, all else equal.
**In our code:** `src/srp/montecarlo/significance.py::minimum_track_record_length`
**Common mistake:** Reading a required observation count as a calendar-day count when the input consists of trading sessions.
**Quick check:** Does a Sharpe below its comparison benchmark yield an infinite required length?
Yes.

### Circular-shift null
**One-line definition:** A circular-shift test randomizes the alignment between a fixed strategy's positions and returns while preserving the sequence within each series.
**Why it matters here:** It offers a diagnostic for whether a selected position path's timing contains information beyond unrelated alignment with the observed return path.
**How it works:** Each null draw rotates the entire position series by a randomly selected nonzero offset, applies the same cost accounting, and calculates Sharpe against the unchanged returns. The empirical upper-tail p-value uses the plus-one correction. This keeps the position and return autocorrelation intact but assumes circular shifts are exchangeable under the null; breaks and changing market regimes can challenge that assumption. The result is for one fixed signal and does not adjust for a search over many models or thresholds.
**Tiny example:** Rotating positions by 20 sessions keeps their clustering but changes which returns they earn; the observed Sharpe is compared with the rotated Sharpes.
**In our code:** `src/srp/montecarlo/permutation.py::circular_shift_test`
**Common mistake:** Calling this a full correction for backtest overfitting after choosing the best signal from many trials.
**Quick check:** Does the test explicitly state that it assumes a fixed selected signal?
Yes.

### Sensitivity analysis
**One-line definition:** Sensitivity analysis reruns a strategy under plausible cost, threshold, and refit-frequency settings to show whether its performance depends on one fragile choice.
**Why it matters here:** Small changes to trading friction or model update cadence can erase apparent excess returns.
**How it works:** The grid accepts a separately generated OOS prediction series for each refit frequency, then applies every requested cost and threshold combination through the same backtest ledger. Each row retains the configuration and full set of performance metrics. The helper never fabricates another refit's predictions from an existing forecast series. Cost is split evenly between commission and slippage in this grid, so users should also inspect asymmetric cost assumptions when appropriate. This is a robustness report rather than a new holdout sample.
**Tiny example:** If a strategy is profitable at 0 bp but negative at 5 bp with the same forecast dates, the estimated edge is cost-sensitive.
**In our code:** `src/srp/montecarlo/sensitivity.py::sensitivity_grid`
**Common mistake:** Calling a threshold sweep on the same OOS sample an independent validation test.
**Quick check:** Does each refit schedule need its own walk-forward predictions?
Yes.
