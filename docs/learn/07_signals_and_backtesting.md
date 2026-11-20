# Signals and backtesting

### Signal-to-position mapping
**One-line definition:** A signal rule converts a forecast into the fraction of portfolio value held long, short, or flat.
**Why it matters here:** A return forecast is not a portfolio until its size, direction, and cash exposure are specified.
**How it works:** Sign positions choose -1, 0, or +1. Threshold positions stay flat inside a dead band. Probability sizing maps an up probability p to 2p-1. Long-only clips negative signals to zero; volatility targeting scales direction by trailing volatility and a leverage cap.
**Tiny example:** The executed signal test maps up probabilities 0.75 and 0.25 to positions +0.5 and -0.5.
**In our code:** `src/srp/backtest/signals.py::prediction_to_position`
**Common mistake:** Comparing strategies with different position sizing as if only the model changed.
**Quick check:** Does a probability of 0.50 create a directional position?
No. It maps to zero.

### Long/short and long-only exposure
**One-line definition:** A long position benefits from a rise; a short position benefits from a fall; long-only can hold cash instead of shorting.
**Why it matters here:** Shorting entails borrow availability, fees, and market-specific restrictions that a price-only forecast does not reveal.
**How it works:** The engine signs returns by position. Long-only ignores negative forecasts; long/short uses both signs. The default benchmark is unlevered buy-and-hold, and the README must disclose that real shorting and execution constraints differ by broker and market.
**Tiny example:** The unit test's long-only rule maps forecasts [0.01, -0.01] at a 0.005 threshold to positions [1, 0].
**In our code:** `src/srp/backtest/signals.py::prediction_to_position`
**Common mistake:** Assuming a simulated short can always be borrowed at the modeled rate.
**Quick check:** Does a long-only flat signal earn the underlying return?
No. It remains in cash for that interval.

### Thresholding and probability sizing
**One-line definition:** Thresholding ignores small forecasts; probability sizing uses classifier confidence to scale exposure continuously.
**Why it matters here:** Tiny predicted returns can be overwhelmed by costs, while full exposure on a weak probability can be too aggressive.
**How it works:** A positive threshold goes long above +θ, short below -θ, and stays flat between. A classifier probability p(up) is centered around 0.5, producing 2p-1 in [-1,1]. Thresholds are selected before the outer test or evaluated as a declared sensitivity grid.
**Tiny example:** The executed unit test converts p(up)=0.75 into 0.5 units and p(up)=0.25 into -0.5 units.
**In our code:** `src/srp/backtest/signals.py::prediction_to_position`
**Common mistake:** Choosing θ after seeing the full backtest equity curve.
**Quick check:** What does a centered probability position of 0 mean?
The model assigns 50% probability to an up move.

### Volatility targeting
**One-line definition:** Volatility targeting scales position size to aim for a chosen annual risk level.
**Why it matters here:** A fixed unit position can create much higher risk during a volatile regime than during a quiet one.
**How it works:** The engine divides target annual volatility by trailing daily volatility times the square root of annualization, applies forecast direction, then clips at the leverage cap. The volatility input is known at close t and is not estimated from the future return.
**Tiny example:** With trailing daily volatility 0.01 and target annual volatility 0.10, the uncapped scale is 0.10/(0.01√252), computed in the signal test.
**In our code:** `src/srp/backtest/signals.py::prediction_to_position`
**Common mistake:** Using full-sample volatility to size historical positions.
**Quick check:** What limits the maximum position?
The configured leverage cap.

### Turnover, commissions, and slippage
**One-line definition:** Turnover is the absolute position change; commissions and slippage charge a fraction of traded notional.
**Why it matters here:** A strategy that trades often can lose a small forecasting advantage to execution costs.
**How it works:** Turnover is absolute current position minus previous position, starting from flat. Commission and slippage bps are applied to turnover; moving from +1 to -1 trades 2 units and incurs two-sided cost. Market impact is not modeled.
**Tiny example:** The executed cost test gets turnover [1, 2, 1] for positions [1, -1, 0], so a 3 bps rate costs [0.0003, 0.0006, 0.0003].
**In our code:** `src/srp/backtest/costs.py::transaction_costs`
**Common mistake:** Charging one fixed cost per day instead of on position changes.
**Quick check:** Does a flat position change incur turnover?
No, unless it is entering or exiting a position.

### Borrow and financing costs
**One-line definition:** Borrow costs accrue on short exposure; financing costs accrue on leverage beyond one times capital.
**Why it matters here:** A gross profitable short or leveraged strategy may have a negative net result after carrying costs.
**How it works:** The cost engine charges annual short borrow rate divided by trading days for each unit of short exposure. Financing is applied to exposure above 1.0; all cost columns remain nonnegative and are subtracted from gross P&L.
**Tiny example:** A one-unit short at a 3% annual borrow rate incurs 0.03/252 daily borrow cost in the executed unit test.
**In our code:** `src/srp/backtest/costs.py::transaction_costs`
**Common mistake:** Charging borrow on long positions or omitting it from short positions.
**Quick check:** Do flat and long-only positions pay short borrow?
No.

### Execution timing
**One-line definition:** Execution timing specifies which realized return interval the signal can earn.
**Why it matters here:** A position shift in the wrong direction can grant a forecast profit before the forecast existed.
**How it works:** The target at t spans the interval chosen for execution: close t to close t+1, or open t+1 to close t+1. The engine multiplies that forward-aligned return by the position formed at t without another shift. Feature engineering selects the matching regression/classification target from the backtest timing setting.
**Tiny example:** The timing test maps positions [+1,-1] to close-to-close returns [+10%,-10%] and earns [+10%,+10%] before costs.
**In our code:** `src/srp/backtest/engine.py::run_backtest`
**Common mistake:** Shifting an already forward-aligned target a second time.
**Quick check:** Does a close-t signal earn the close-t to close-t+1 target?
Yes, under the documented close-to-close mode.

### Paper trading and market impact
**One-line definition:** Paper trading records simulated trades without sending orders to a broker.
**Why it matters here:** Historical models and vendor quotes do not guarantee a live fill, available borrow, or stable price impact.
**How it works:** The backtester applies explicit bps, borrow, and financing assumptions, but it does not model queue position, market impact, taxes, or broker rules. Live Market Mode remains simulation only and must preserve every prediction before its outcome.
**Tiny example:** The flat-position unit test produces zero gross return and zero cost on all 3 simulated dates.
**In our code:** `src/srp/backtest/engine.py::run_backtest`
**Common mistake:** Presenting simulated fills as executable investment advice.
**Quick check:** Does this framework place broker orders?
No. It only computes research and paper results.
