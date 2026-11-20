"""Universe configuration helpers. Concept: docs/learn/02_data_layer.md#survivorship-bias"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml


def load_universe(source: str | Path | Iterable[str]) -> list[str]:
    """Load unique ticker symbols from an iterable, YAML, or plain-text file."""
    if isinstance(source, Iterable) and not isinstance(source, (str, Path)):
        items = list(source)
    else:
        path = Path(source)
        if not path.exists():
            items = str(source).replace(",", " ").split()
        elif path.suffix.lower() in {".yaml", ".yml"}:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                items = loaded.get("tickers", [])
            else:
                items = loaded or []
        else:
            items = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    normalized = list(dict.fromkeys(str(t).strip().upper() for t in items if str(t).strip()))
    if not normalized:
        raise ValueError("ticker universe is empty")
    return normalized
