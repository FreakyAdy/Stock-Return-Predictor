# Leakage and lookahead

### Target alignment
**One-line definition:** A target is the future quantity the model is asked to predict.
**Why it matters here:** A one-row shift mistake can make a model appear accurate because its label is already present in its input.
**How it works:** For each date t, the default regression label is `log(Close[t+1] / Close[t])`; next-open execution switches it to `log(Close[t+1] / Open[t+1])`. Features at t use bars available through that same close. Classification stores a binary label (one for up, zero for nonpositive) and can mark tiny moves unlabeled with a dead-zone threshold.
**Tiny example:** The default live AAPL close-to-close return from 2025-01-02 to 2025-01-03 was -0.00201145; the target is attached to the first date. A next-open config instead labels that date with the following session's open-to-close move.
**In our code:** `src/srp/features/targets.py::build_targets`
**Common mistake:** Shifting features instead of the target and silently forecasting a return already observed.
**Quick check:** Which date labels the return from close t to close t+1?
Date t, when the signal is formed.

### Lookahead bias and the perturbation check
**One-line definition:** Lookahead bias occurs when information from after a decision time leaks into the feature calculation or evaluation.
**Why it matters here:** A future price, return, or revised transform can make a backtest impossible to reproduce live.
**How it works:** Rolling operations are trailing; market context aligns only to available dates; the test changes every OHLCV observation after a chosen time and verifies each feature family at that time remains unchanged. The target is intentionally excluded because it depends on the next close.
**Tiny example:** The executed test checks 7 groups: returns, moving averages, volatility, momentum, volume, market context, and calendar features.
**In our code:** `tests/test_features.py::test_no_lookahead_all_feature_families`
**Common mistake:** Comparing targets in a no-lookahead assertion; the target is supposed to change when the next close changes.
**Quick check:** What should stay identical after future bars are perturbed?
Every feature value at the chosen date.

### Target-feature separation
**One-line definition:** Target-feature separation ensures label columns and obvious future columns never enter the model matrix.
**Why it matters here:** Correct target shifting is not enough if a later join accidentally copies that label into X.
**How it works:** `split_features_target` removes target columns before creating X. `validate_feature_columns` rejects exact target names and conventional `target`, `future`, `label`, or `lead` tokens. This is a guardrail, not a proof against every cleverly named leakage column.
**Tiny example:** A feature named `shifted_future_target` raises a leakage error in the executed sanity test.
**In our code:** `src/srp/features/pipeline.py::validate_feature_columns`
**Common mistake:** Assuming a model API can identify a leaked column from its numeric values alone.
**Quick check:** Does the detector prove every surviving column is safe?
No. Chronology and domain review remain necessary.

### Fold-local scaling
**One-line definition:** Scaling learns feature centers and spreads from a training window, then reuses those values on later data.
**Why it matters here:** Fitting a scaler on the whole history lets test-period distributions influence the training representation.
**How it works:** Ridge and Logistic use a pipeline with a median imputer and standard scaler fitted inside each outer training fold. The LSTM also fits its imputer and scaler only on the rows passed to `fit`; test rows are transformed with those saved parameters.
**Tiny example:** The executed test replaces a test-period feature with 1,000,000,000 and confirms the fitted training mean remains exactly the mean of the first 50 training rows.
**In our code:** `src/srp/models/factory.py::LinearModel.fit`
**Common mistake:** Scaling the full dataset before calling a time-series split.
**Quick check:** Does a held-out extreme value move the fitted training mean?
No. It is only transformed after the mean is learned.
