"""Run-scoped directories, immutable provenance, and event recording.

Concept: docs/learn/11_engineering_practices.md#reproducible-run-artifacts
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from srp.config import AppConfig
from srp.events.bus import EventBus, EventEmitter
from srp.events.recorder import EventRecorder
from srp.live.state import EventHub


def _json_safe(value: Any) -> Any:
    """Normalize nested Python/numpy values to strict JSON-compatible primitives."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (ValueError, TypeError):
            pass
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def git_revision() -> str | None:
    """Return the current commit when the workspace is a Git repository."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class RunSession:
    """Resources shared by the CLI, Streamlit, and live event server."""

    run_id: str
    run_dir: Path
    bus: EventBus
    emitter: EventEmitter
    recorder: EventRecorder
    hub: EventHub
    cancel_event: threading.Event

    def write_json(self, name: str, value: Any) -> Path:
        path = self.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(
            json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        temp.replace(path)
        return path

    def close(self, final_state: dict[str, Any] | None = None) -> None:
        """Drain and close recorder resources after the pipeline emits its terminal event."""
        self.bus.close()
        snapshot = self.hub.snapshot(self.run_id)
        if final_state is not None:
            snapshot["summary"] = final_state.get("summary", final_state)
        sequence = snapshot.get("sequence", 0)
        self.recorder.write_snapshot(snapshot, max(sequence, 1) if isinstance(sequence, int) else 1)
        self.recorder.close()


def create_run_session(
    output_dir: str | Path, run_id: str | None = None, *, hub: EventHub | None = None
) -> RunSession:
    """Create a unique run directory and attach an append-only event recorder."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    identifier = run_id or uuid.uuid4().hex[:12]
    run_dir = root / f"{timestamp}_{identifier}"
    run_dir.mkdir(parents=False, exist_ok=False)
    bus = EventBus(max_queue_size=10_000)
    materialized_state = hub or EventHub()
    bus.subscribe(materialized_state.publish)
    recorder = EventRecorder(
        run_dir, snapshot_provider=lambda: materialized_state.snapshot(identifier)
    )
    recorder.attach(bus)
    emitter = EventEmitter(bus, identifier)
    return RunSession(
        identifier,
        run_dir,
        bus,
        emitter,
        recorder,
        materialized_state,
        threading.Event(),
    )


def write_run_manifest(session: RunSession, config: AppConfig) -> None:
    """Persist the resolved settings and key execution provenance before work begins."""
    config_path = session.run_dir / "config.resolved.yaml"
    config_path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    try:
        from importlib.metadata import PackageNotFoundError, version

        package_names = ["stock-return-predictor", "numpy", "pandas", "scikit-learn", "yfinance"]
        package_versions: dict[str, str | None] = {}
        for package in package_names:
            try:
                package_versions[package] = version(package)
            except PackageNotFoundError:
                package_versions[package] = None
    except ImportError:  # pragma: no cover - stdlib always supplies importlib.metadata
        package_versions = {}
    session.write_json(
        "manifest.json",
        {
            "run_id": session.run_id,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "git_revision": git_revision(),
            "python": sys.version,
            "platform": platform.platform(),
            "pid": os.getpid(),
            "seed": config.model.random_seed,
            "monte_carlo_seed": config.monte_carlo.seed,
            "packages": package_versions,
        },
    )
