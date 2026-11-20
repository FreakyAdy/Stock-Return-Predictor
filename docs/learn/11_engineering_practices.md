# Engineering practices

### Configuration-driven runs
**One-line definition:** Run settings live in a validated YAML file instead of being hidden in source edits.
**Why it matters here:** Each result needs a reproducible record of universe, dates, model, and costs.
**How it works:** Pydantic rejects unknown keys and invalid ranges; `load_config` reads YAML into typed nested settings shared by the CLI and app.
**Tiny example:** Running the current loader reports 7 tickers, 1,260 initial training rows, and 10,000 bootstrap resamples.
**In our code:** `src/srp/config.py::load_config`
**Common mistake:** Silently accepting an unknown key can make a typo look like an intentional experiment.
**Quick check:** What does the loader do with an unrecognized setting?
It rejects the configuration.
