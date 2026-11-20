# Models

### Shared model interface
**One-line definition:** A model exposes the same fit, predict, probability, importance, and persistence operations regardless of its algorithm.
**Why it matters here:** Walk-forward validation and the Live Lab need to swap models without changing the backtest's timing or data contract.
**How it works:** `BaseModel` defines the shared interface. Each fit receives only its training frame; point predictions and optional probabilities use the supplied test rows. Fitted models can be saved and loaded through joblib, and the model factory maps validated settings to an implementation.
**Tiny example:** The executed save/load test serializes one fitted 10-tree forest and confirms the restored object returns exactly the same 20 predictions.
**In our code:** `src/srp/models/base.py::BaseModel`
**Common mistake:** Letting one model return a DataFrame and another return an unrelated nested structure.
**Quick check:** Do callers need a separate backtester for every model type?
No. They use the common prediction interface.

### Zero, mean, and momentum baselines
**One-line definition:** Baselines make deliberately simple forecasts that a complex model must beat out of sample.
**Why it matters here:** Without a reference, a model can look useful while only reproducing zero returns, the training average, or yesterday's move.
**How it works:** Zero predicts zero for regression and neutral 50% probability for classification. Mean predicts only the training-window mean or up-rate. Momentum repeats the latest completed return or its sign. Each baseline is refit using the same walk-forward training windows.
**Tiny example:** The default RF config requests 150 trees, but the zero baseline still predicts exactly 0 for every row; both values are read from the executed settings and predictor.
**In our code:** `src/srp/models/baselines.py::BaselineModel.predict`
**Common mistake:** Comparing a model to a baseline fitted on a different date range.
**Quick check:** Does the mean baseline see any test labels?
No. Its mean is computed in `fit` from training labels only.

### Ridge regression
**One-line definition:** Ridge regression is linear least squares with a penalty that shrinks large coefficients.
**Why it matters here:** Correlated indicators can make ordinary coefficients unstable, especially when the signal is weak relative to daily noise.
**How it works:** The implementation imputes missing feature values and standardizes columns in a pipeline fitted on the current training fold, then fits Ridge with alpha 10. Its prediction remains a return-valued continuous score.
**Tiny example:** The unit test fits on 60 earlier rows and receives exactly 20 predictions for the later 20 rows.
**In our code:** `src/srp/models/factory.py::make_model`
**Common mistake:** Fitting the scaler once before walk-forward validation.
**Quick check:** Does alpha penalize large coefficients?
Yes. Larger alpha increases shrinkage.

### Logistic regression
**One-line definition:** Logistic regression maps a weighted feature sum to a probability of an up session.
**Why it matters here:** Probabilities let a classification signal express confidence rather than only a hard direction.
**How it works:** The model uses an imputer, train-fold scaler, and LogisticRegression with a fixed seed. The classifier target is binary: positive return is class one; nonpositive return is class zero. Its probability is kept separately from the realized return.
**Tiny example:** The executed model test asks the classifier for a 20-row test set and receives a 20-by-2 probability matrix, one column per class.
**In our code:** `src/srp/models/factory.py::LinearModel.predict_proba`
**Common mistake:** Treating a 60% predicted probability as a 60% expected return.
**Quick check:** What does the probability represent?
The model's estimated chance of an up label, not return magnitude.

### Random Forest
**One-line definition:** A Random Forest averages many decision trees trained on bootstrapped samples and feature subsets.
**Why it matters here:** It can capture nonlinear interactions, but it can also fit noise when trees are too deep or leaves too small.
**How it works:** The implementation uses train-only median imputation, a fixed random seed, configurable tree count, depth, leaf size, and feature sampling. Trees are added in batches of at most 25 so progress events can report real completed-tree counts.
**Tiny example:** The standalone test builds 10 trees and verifies the loaded model returns predictions identical to the saved model.
**In our code:** `src/srp/models/random_forest.py::RandomForestModel.fit`
**Common mistake:** Calling a high training score evidence of return predictability.
**Quick check:** Are the trees trained on future folds?
No. Each fold constructs a new forest from its training window.

### Gradient boosting
**One-line definition:** Gradient boosting adds small trees sequentially to correct residual errors from earlier trees.
**Why it matters here:** It is a stronger nonlinear tabular comparison, but its tuning can easily overfit a small validation history.
**How it works:** The optional LightGBM model uses a fixed seed, conservative learning rate, shallow leaf count, and train-only median imputation. It is an explicit install extra; selecting it without the extra raises a clear dependency error.
**Tiny example:** The default model name is `random_forest`, so loading the shipped config does not import or silently substitute LightGBM.
**In our code:** `src/srp/models/gbm.py::LightGBMModel.fit`
**Common mistake:** Treating boosting's ability to fit complex patterns as evidence that those patterns persist.
**Quick check:** Does the default run silently switch to LightGBM if it is absent?
No. Model choice is explicit.

### Long short-term memory network
**One-line definition:** An LSTM is a recurrent neural network that learns how information should persist across an input sequence.
**Why it matters here:** It tests whether recent feature sequences contain structure that single-row tabular models miss, at a higher overfitting and compute risk.
**How it works:** The model turns the last N feature rows into a sequence, standardizes using its training fold, trains a regression Huber head or binary BCE head, clips gradients, schedules the learning rate, and selects epochs using a later chronological validation tail.
**Tiny example:** The executed smoke test uses a 5-row window, 4 hidden units, and 2 epochs, then returns 10 class-probability rows.
**In our code:** `src/srp/models/lstm.py::LSTMModel.fit`
**Common mistake:** Randomly shuffling sequence dates into training and validation.
**Quick check:** Can a test window use earlier feature history?
Yes, because that history was already observable at the test date.

### Bias, variance, and overfitting
**One-line definition:** Bias is model rigidity; variance is sensitivity to the particular sample used for fitting.
**Why it matters here:** Next-day returns have weak signal, so a flexible model can memorize noise and appear skilled in sample.
**How it works:** Ridge constrains coefficients; forest depth and leaf size control tree complexity; the LSTM has hidden size, dropout, and early stopping. Chronological test folds measure whether fitted patterns survive later dates.
**Tiny example:** The default forest caps tree depth at 6 and requires at least 20 observations per leaf, settings parsed from the actual YAML config.
**In our code:** `src/srp/config.py::ModelConfig`
**Common mistake:** Reducing training error while repeatedly checking the same test period.
**Quick check:** Can a high-variance model still have low training error?
Yes, even when its later-period predictions fail.

### Early stopping and training diagnostics
**One-line definition:** Early stopping ends neural training when validation loss stops improving.
**Why it matters here:** More epochs can fit noise after the useful pattern has been learned.
**How it works:** The LSTM records training and chronological validation loss per epoch, steps a plateau learning-rate scheduler, clips gradients at norm 1, and stops after five stale epochs. If attached, the event bus receives actual loss, learning rate, gradient norm, and stop-marker values.
**Tiny example:** The two-epoch smoke test reports a best epoch between 1 and 2, selected only from its validation losses.
**In our code:** `src/srp/models/lstm.py::LSTMModel.fit`
**Common mistake:** Choosing the epoch that performs best on the outer test fold.
**Quick check:** Which observations choose the stopping epoch?
The time-ordered validation tail inside the training window.

### Impurity and permutation importance
**One-line definition:** Impurity importance sums tree split improvements; permutation importance measures score loss after shuffling a feature.
**Why it matters here:** Importance is a diagnostic for model behavior, not proof that a feature causes returns or will remain useful.
**How it works:** Random Forest exposes impurity values from fitted trees. The shared routine shuffles one held-out feature at a time, repeats the score calculation, and reports the change in error or accuracy. The final fold is used to limit repeated compute.
**Tiny example:** The RF unit test verifies that importance includes both configured model input columns, `ret_lag_1` and `feature_x`.
**In our code:** `src/srp/models/base.py::permutation_importance`
**Common mistake:** Reading correlated features' split importance as a stable ranking across regimes.
**Quick check:** Does permutation importance use training data only?
No. It is calculated on a held-out fold to avoid an in-sample importance score.
