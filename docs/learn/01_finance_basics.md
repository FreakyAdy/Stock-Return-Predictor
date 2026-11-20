# Finance basics

### OHLCV bars
**One-line definition:** One daily bar records open, high, low, close, and traded volume.
**Why it matters here:** These fields describe the day available after the close and supply inputs for range, return, and liquidity features.
**How it works:** The downloader turns each market session into one dated row. Close-to-close returns use the adjusted close; range estimators use the day's adjusted high, low, open, and close. Volume is carried for activity features.
**Tiny example:** The AAPL request for 2025-01-02 through 2025-01-10 returned 5 daily rows with the five OHLCV columns.
**In our code:** `src/srp/data/downloader.py::_column_frame`
**Common mistake:** Treating a daily bar as if all its values were known before the market closed.
**Quick check:** When can a feature use that session's close?
After the close, for a prediction made at close t.

### Adjusted and raw prices
**One-line definition:** Raw prices are quoted historical trades; adjusted prices rescale history for corporate actions.
**Why it matters here:** A stock split can make a raw price fall sharply without an investor losing the same percentage of wealth, and cash distributions affect total return.
**How it works:** The downloader sets `auto_adjust=True`, so yfinance returns OHLC on its adjusted basis. The model uses these transformed close values for returns and transformed OHLC values for range estimators. We do not mix an adjusted close with raw intraday ranges.
**Tiny example:** The live adjusted AAPL close on 2025-01-02 was 241.909332 in the run recorded during development.
**In our code:** `src/srp/data/downloader.py::download_prices`
**Common mistake:** Assuming a vendor's default adjustment option is permanent. The request sets it explicitly.
**Quick check:** Are the OHLC fields requested as raw prices?
No. The request explicitly uses automatic adjustment.

### Splits and dividends
**One-line definition:** A split changes share count and quoted price; a dividend transfers cash to shareholders.
**Why it matters here:** A price-only raw series can make either event look like an artificial return or omit cash from the return measure.
**How it works:** Yahoo's adjusted historical prices account for split and distribution adjustments. With auto-adjust enabled, the close-to-close series is intended to measure reinvested total-return changes; action rows are also requested for audit context. This is still vendor data, not a corporate-action ledger we independently reconcile.
**Tiny example:** The AAPL next-session log return for 2025-01-02 was -0.00201145 using the two adjusted closes returned by the data call.
**In our code:** `src/srp/data/downloader.py::download_prices`
**Common mistake:** Combining raw close with a dividend-adjusted close and calling the result one consistent series.
**Quick check:** Does a split itself represent an economic loss in adjusted data?
No. Adjustment rescales pre-split prices to make returns comparable.

### Simple and log returns
**One-line definition:** A simple return is the fractional price change; a log return is the natural logarithm of the price ratio.
**Why it matters here:** Prices trend and depend on nominal scale, while returns measure comparable changes and combine conveniently across time.
**How it works:** Simple return is P(t)/P(t-1)-1. Log return is ln(P(t)/P(t-1)); log returns add across consecutive intervals. The target is a one-session log return from close t to close t+1.
**Tiny example:** On the live AAPL sample, the 2025-01-02 to 2025-01-03 log return was -0.00201145; the corresponding simple return was -0.00200943.
**In our code:** `src/srp/features/targets.py::build_targets`
**Common mistake:** Training a next-day model on the price level, which can reward a trend without forecasting a return.
**Quick check:** What does a log return of 0.01 approximately mean for a small move?
About a one-percent increase over that interval.

### Stationarity and normalized features
**One-line definition:** A stationary series has statistical behavior that does not drift with calendar time.
**Why it matters here:** A model can memorize nominal scale or a long market trend instead of learning a repeatable relationship.
**How it works:** The feature code uses returns, normalized moving-average distances, rolling volatility, bounded ratios, and trailing z-scores rather than raw price columns. These transformations reduce scale drift; they do not prove strict stationarity or remove volatility clustering.
**Tiny example:** On AAPL at 2024-12-30, the trailing 20-day price/SMA distance was 0.0117623, a relative gap instead of a dollar price.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Calling any transformed input stationary without checking its behavior across regimes.
**Quick check:** Does normalization guarantee that a feature is stationary?
No. It is a design step, not a statistical proof.

### Efficient markets and signal-to-noise
**One-line definition:** The efficient-market hypothesis says prices incorporate available information quickly; signal-to-noise compares predictable structure with random return variation.
**Why it matters here:** Daily returns are noisy, and a model can appear successful by chance after enough experiments.
**How it works:** The framework treats an edge as a question. It evaluates predictions on later dates, compares them with simple baselines, and checks uncertainty with dependent resampling and null tests. A weak or insignificant result is a valid outcome.
**Tiny example:** The 5 observed AAPL closes from the live data request produced 4 next-session labels; that tiny sample cannot establish a durable edge.
**In our code:** `src/srp/validation/walk_forward.py::walk_forward_predict` (implemented in the validation phase)
**Common mistake:** Assuming a complex model must discover a profitable signal because it has many inputs.
**Quick check:** Can a positive backtest alone prove prediction skill?
No. It needs genuinely out-of-sample evidence and uncertainty analysis.
