# Features

### Lagged returns
**One-line definition:** Lagged returns are recent close-to-close percentage changes available at prediction time.
**Why it matters here:** They expose short-term momentum, reversals, and volatility clustering without giving the model nominal price levels.
**How it works:** The code takes the log difference of adjusted closes and names the current completed return `ret_lag_1`; additional columns hold older completed returns. All are backward-looking.
**Tiny example:** For AAPL on 2024-12-30, the computed `ret_lag_1` was -0.01335224.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Shifting the return in the wrong direction and accidentally using the next session.
**Quick check:** Does `ret_lag_1` contain a return ending at t or t+1?
It contains the return ending at t.

### Moving-average distances
**One-line definition:** Moving-average features measure price distance from a trailing average and relative position of short and long averages.
**Why it matters here:** They summarize trend persistence without putting a company's dollar share price into the model.
**How it works:** The code divides close by a trailing SMA or EMA and subtracts one. Crossovers divide a shorter SMA by a longer SMA and subtract one. Windows are calculated through close t only.
**Tiny example:** AAPL's 2024-12-30 close was 1.17623% above its 20-session SMA in the live feature calculation.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Comparing raw averages across a $20 stock and a $200 stock.
**Quick check:** What does `price_sma_20 = 0` mean?
The close equals its trailing 20-session average.

### Rolling volatility and range estimators
**One-line definition:** Rolling volatility measures recent return dispersion; range estimators use high/low/open/close movement within sessions.
**Why it matters here:** Risk changes over time, and two sessions with the same close return can have very different intraday ranges.
**How it works:** Standard deviations use trailing log returns. Parkinson uses the high-low range, while Garman-Klass combines high-low and close-open information. Their rolling windows include only current and earlier bars.
**Tiny example:** On AAPL 2024-12-30, trailing 20-day volatility was 0.01027093 and Parkinson range volatility was 0.01035331.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Treating a volatility estimate as a forecast guaranteed to match tomorrow's movement.
**Quick check:** Are the range estimators computed from future highs and lows?
No. They use completed bars through t.

### Momentum and mean reversion
**One-line definition:** Momentum measures trailing cumulative movement; mean reversion measures distance from recent behavior that may later narrow.
**Why it matters here:** These are plausible but competing hypotheses for short-horizon returns, so both should be measured rather than assumed.
**How it works:** The feature set compounds trailing log returns into 5-, 10-, 20-, 60-, and 120-session simple returns. Rolling price z-scores express the current close relative to its trailing mean and standard deviation.
**Tiny example:** AAPL's computed 20-session momentum at 2024-12-30 was 0.06265527, or 6.2655% over that trailing window.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Calling a large positive momentum value a next-day forecast; it only describes history.
**Quick check:** Does a price z-score use an expanding full-sample mean?
No. It uses a rolling backward-looking window.

### RSI, MACD, and Bollinger features
**One-line definition:** RSI summarizes gains versus losses, MACD compares fast and slow exponential averages, and Bollinger %B locates close within trailing bands.
**Why it matters here:** These familiar indicators encode different versions of trend and stretch that can be tested as features.
**How it works:** RSI uses Wilder smoothing and is scaled to 0–1. MACD and its signal are divided by close to remove price scale. Bollinger %B is a normalized position between bands computed from a trailing mean and standard deviation.
**Tiny example:** On AAPL 2024-12-30, scaled RSI was 0.60225518, normalized MACD was 0.02250526, and Bollinger %B was 0.63205178.
**In our code:** `src/srp/features/engineering.py::_rsi`
**Common mistake:** Treating an indicator threshold as a trading rule before out-of-sample testing.
**Quick check:** Is MACD stored as a raw dollar difference?
No. The code divides it by adjusted close.

### Volume and dollar activity
**One-line definition:** Volume features compare traded activity with its own history and use signed volume as a compact accumulation measure.
**Why it matters here:** High or unusual activity can accompany information arrival, liquidity changes, or simply noisy trading.
**How it works:** Log volume and log dollar volume receive trailing z-scores; current volume is divided by trailing average volume. OBV change is a trailing signed-volume sum divided by total volume, making it scale relative.
**Tiny example:** AAPL's 20-session volume z-score on 2024-12-30 was -0.52605021, below its trailing log-volume average.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Using raw cumulative OBV, whose scale grows with a ticker's history and share count.
**Quick check:** Is the stored OBV feature a lifetime cumulative total?
No. It is normalized over the latest 20 sessions.

### Market context, beta, and correlation
**One-line definition:** Market-context features describe broad-market movement and how the target asset has recently co-moved with it.
**Why it matters here:** A stock's movement may reflect market-wide conditions rather than stock-specific information.
**How it works:** The feature code adds SPY return and volatility, 60-session rolling beta and correlation, and a trailing standardized VIX level plus VIX changes. For NSE symbols, US context is shifted one session because the US market closes later.
**Tiny example:** AAPL's 60-session SPY beta was 0.70327957 on 2024-12-30; its rolling correlation was 0.52966048.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Joining a later-closing market's same-date value to an earlier local close.
**Quick check:** Does a same-date SPY close enter an NSE feature row?
No. The context series is shifted one session for `.NS` symbols.

### Calendar features
**One-line definition:** Calendar features encode recurring position in the week, year, and month.
**Why it matters here:** Trading activity and returns can vary around recurring calendar effects, though those patterns may be unstable.
**How it works:** Weekday and month are converted to sine/cosine pairs so adjacent periods remain close on a circle. Day-of-month is similarly cyclic, and `turn_of_month` flags the first or last three calendar days.
**Tiny example:** The AAPL feature row for Monday 2024-12-30 had `dow_sin = 0` and `turn_of_month = 1`.
**In our code:** `src/srp/features/engineering.py::engineer_features`
**Common mistake:** Using an integer weekday that implies Friday is far from Monday.
**Quick check:** Do calendar features include the realized next-day return?
No. They are derived from the date only.
