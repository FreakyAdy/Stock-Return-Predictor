# Build log

## Phase 1 — repository foundation
- Initialized the repository and committed the architecture, data-flow, risk, and phase plan before implementation.
- Added strict Pydantic settings, YAML defaults, and exact dependency pins; the LSTM dependency is an explicit extra so CPU installs do not download a large framework unnecessarily.
- The first config test exposed recursive assignment from a Pydantic after-validator; normalization now uses `object.__setattr__`, and all 3 configuration tests pass.
- The parsed default specifies 7 tickers, 1,260 initial training observations, and 10,000 bootstrap resamples; these values came from executing the loader.
