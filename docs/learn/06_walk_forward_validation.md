# Walk-forward validation

### Why random splits fail for time series
**One-line definition:** A random split mixes earlier and later dates between training and evaluation.
**Why it matters here:** A forecast made in the past cannot use information from later market regimes, so random splits can leak temporal structure.
**How it works:** The framework sorts the input index, rejects duplicate or non-increasing dates, and advances a test window only after its training window. The resulting OOS predictions are concatenated chronologically.
**Tiny example:** The executed walk-forward test leaves 2 embargoed rows before every test block rather than shuffling those dates elsewhere.
**In our code:** `src/srp/validation/walk_forward.py::walk_forward_predict`
**Common mistake:** Calling `train_test_split(shuffle=True)` on dated return observations.
**Quick check:** Can a training row occur later than its test row?
No.

### Expanding and rolling windows
**One-line definition:** An expanding window keeps all past training data; a rolling window keeps only a fixed recent span.
**Why it matters here:** Expanding windows use more history, while rolling windows can adapt faster when market behavior changes.
**How it works:** Each fold calculates training positions from dates before its test segment. In rolling mode, the left edge moves forward once the configured window is full. Refit frequency limits how many test sessions share one fitted model.
**Tiny example:** In the executed splitter test, a rolling window of 12 rows never produces more than 12 training indices.
**In our code:** `src/srp/validation/walk_forward.py::iter_walk_forward_folds`
**Common mistake:** Choosing expanding versus rolling after inspecting the outer test results.
**Quick check:** Which mode discards the oldest training rows?
Rolling mode.

### Purging and embargo
**One-line definition:** Purging removes overlapping label information; embargo leaves a gap before testing.
**Why it matters here:** A label at t uses the next close, so training observations too close to a test block can share outcome information.
**How it works:** The splitter ends training at least `embargo` rows before the first test row. Every subsequent refit applies the same rule. The validation tests assert the index inequality directly.
**Tiny example:** With a 2-row embargo, the last training index plus 2 is strictly earlier than the first test index.
**In our code:** `src/srp/validation/walk_forward.py::iter_walk_forward_folds`
**Common mistake:** Treating a gap as a replacement for chronological splitting.
**Quick check:** Does an embargo justify a random split?
No. It only separates adjacent chronological windows.

### Nested time-series tuning
**One-line definition:** Nested tuning chooses hyperparameters using chronological splits contained only inside an outer training window.
**Why it matters here:** If the outer test period selects a tree depth or feature setting, its predictions are no longer genuinely out of sample.
**How it works:** The RF search uses `TimeSeriesSplit` with a gap, evaluates its candidate grid on the supplied outer-training rows, returns the winner, and then refits that setting on the same outer-training window. The outer test rows are not passed to the tuner.
**Tiny example:** The current executed tuner evaluates 16 combinations of tree count, depth, leaf size, and feature sampling.
**In our code:** `src/srp/validation/tuning.py::tune_random_forest`
**Common mistake:** Reusing the outer test block to break ties between several models.
**Quick check:** Can the tuner inspect the outer test target?
No.

### Data snooping and trial counts
**One-line definition:** Data snooping is repeatedly searching the same history until a lucky model or rule appears.
**Why it matters here:** The best result among many trials can look meaningful even when every candidate has no true edge.
**How it works:** Walk-forward results record how many model fits and candidate configurations were tried. The later Deflated Sharpe calculation uses the configuration count to account for multiple comparisons; it cannot undo undocumented manual experimentation.
**Tiny example:** With tuning disabled, the current model configuration count is 1; enabling RF tuning records 16 candidates.
**In our code:** `src/srp/validation/walk_forward.py::WalkForwardResult`
**Common mistake:** Reporting only the winner and hiding all unsuccessful settings.
**Quick check:** Does counting trials remove all risk of overfitting?
No. It makes one important source of optimism visible.
