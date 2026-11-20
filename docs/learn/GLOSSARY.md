# Glossary

- **Adjusted close:** Closing price adjusted for splits and cash distributions, as provided by the data vendor.
- **Backtest:** Historical simulation of a strategy using information available at each historical decision time.
- **Cache:** Local copy of downloaded data that avoids repeat requests and supports reproducibility.
- **Configuration:** Validated settings that define a run without editing source code.
- **Embargo:** Deliberate gap between training labels and a validation period.
- **Feature:** Input variable known at the time a prediction is made.
- **Event bus:** Bounded in-process queue that dispatches timestamped pipeline observations to subscribers.
- **Forward test:** Live recording of predictions before their outcomes become known.
- **Leakage:** Use of information unavailable at the prediction time during training or evaluation.
- **Log return:** Natural logarithm of the ratio of two consecutive prices.
- **Monte Carlo:** Repeated random resampling or simulation used to study uncertainty.
- **Out-of-sample:** Observations not used to fit or select the model producing their predictions.
- **Parquet:** Columnar file format used for typed analytical data.
- **JSON Lines:** Text format with one self-contained JSON object per line, suited to append-only event logs.
- **Target:** Quantity a model is trained to predict.
- **Walk-forward validation:** Chronological evaluation that trains on the past and tests on later observations.
- **Survivorship bias:** Historical evaluation distortion caused by including only assets that survive or remain listed today.
- **yfinance:** Open-source Python client for retrieving market data exposed by Yahoo Finance.
