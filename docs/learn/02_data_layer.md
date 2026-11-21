# Data layer

### yfinance and its limits
**One-line definition:** yfinance is an open-source client for Yahoo Finance's public market data interface.
**Why it matters here:** It gives this project real daily bars, but vendor corrections, rate limits, symbol history, and use terms limit what a backtest can claim.
**How it works:** The downloader requests daily OHLCV with automatic price adjustment explicitly enabled. It flattens either common MultiIndex layout, normalizes dates, and retries failed or empty responses with increasing delays.
**Tiny example:** A live AAPL request returned 5 sessions from 2025-01-02 through 2025-01-08; the first adjusted close was 241.909317.
**In our code:** `src/srp/data/downloader.py::download_prices`
**Common mistake:** Assuming Yahoo's default adjustment setting never changes. The request sets it directly.
**Quick check:** Does `Close` from this request mean unadjusted historical close?
No. The explicit automatic adjustment applies to OHLC prices.

### Parquet cache and provenance
**One-line definition:** A cache is a local copy of downloaded data with metadata that identifies where it came from and when it was fetched.
**Why it matters here:** Repeated requests can change after vendor corrections and can hit rate limits, so each run needs to know which bytes it used.
**How it works:** The cache key includes symbol and requested dates. The parquet file is paired with JSON metadata containing download time, row count, yfinance version, date range, and a SHA-256 digest. Stale or altered files are treated as cache misses.
**Tiny example:** Saving the 5-row AAPL sample produces one parquet object and metadata; a digest mismatch makes `load` return no data.
**In our code:** `src/srp/data/cache.py::ParquetCache.save`
**Common mistake:** Trusting that a file is valid just because it exists. Here the recorded digest must match.
**Quick check:** What happens when `refresh` is enabled?
The cache is bypassed and the service fetches the data again.

### Validation findings
**One-line definition:** Data validation reports defects and suspicious observations before they become model inputs.
**Why it matters here:** A missing session or malformed price can distort returns; an extreme move may be real, so the system must flag it visibly rather than erase it.
**How it works:** Checks cover date ordering and duplicates, exchange sessions, positive OHLC prices, zero-volume streaks, extreme daily returns, and minimum history. The policy can fail, warn, or drop structurally invalid rows; return outliers remain review flags.
**Tiny example:** The unit test changes one close from 100 to 200, and the executed validator emits an `absurd_return` finding.
**In our code:** `src/srp/data/validation.py::validate_data`
**Common mistake:** Silently deleting a large return because it looks implausible. The report keeps that observation visible.
**Quick check:** Are extreme returns automatically deleted under the `drop` policy?
No. They are still reported for review.

### Empty bars and rolling features
**One-line definition:** An empty bar is a date row whose required OHLCV fields are all missing, not a zero-return market session.
**Why it matters here:** A placeholder row on a holiday can break every trailing rolling window. With a 200-observation moving average, one empty row can leave that feature missing for roughly the next 200 bars; the training split then silently loses many later forecast dates.
**How it works:** Validation records the symbol and date, counts the removed row, and removes all-empty OHLCV placeholders before feature construction even under the default `warn` policy. The daily-session check then distinguishes a non-session placeholder from a genuinely missing exchange session. Partially missing bars receive a separate finding.
**Tiny example:** The full Yahoo history contained all-empty rows on May 25 and September 7, 2026. Removing those rows restored valid SPY features and OOS labels through November 2026.
**In our code:** `src/srp/data/validation.py::validate_data` and `tests/test_data.py::test_validation_removes_empty_holiday_bars_even_under_warn_policy`.
**Common mistake:** Counting rows without checking whether their price fields contain usable values.
**Quick check:** Are the two holiday rows counted as zero-return observations?
No. They are reported and removed before returns and rolling features are computed.

### Survivorship bias
**One-line definition:** Survivorship bias appears when a historical sample contains today's surviving symbols but omits firms that later failed, merged, or delisted.
**Why it matters here:** The default universe is a set of familiar current tickers, so its historical portfolio results can be rosier than a point-in-time investable universe.
**How it works:** Each downloaded symbol is evaluated over its available history, but the current implementation does not reconstruct historical index membership or delisted securities. Reports disclose the limitation; a point-in-time constituent source is needed to quantify it credibly.
**Tiny example:** The configured universe contains 6 liquid securities plus VIX; this count is produced by loading `configs/default.yaml`.
**In our code:** `src/srp/config.py::DataConfig`
**Common mistake:** Treating today's symbols as if they were known constituents in every past year.
**Quick check:** Can this project claim to have quantified delisting bias from its default universe?
No. The list lacks a historical constituent and delisted-security record.
