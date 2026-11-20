"""CLI entry points for validated stock-return research runs and event replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from srp.config import AppConfig, load_config
from srp.events.replay import replay_events
from srp.events.schema import EventEnvelope
from srp.pipeline import execute_research
from srp.reporting.session import create_run_session

app = typer.Typer(
    name="srp",
    help="Leakage-aware stock return research and cost-aware backtesting.",
    no_args_is_help=True,
)


def _config(config_path: Path, output_dir: Path | None) -> AppConfig:
    settings = load_config(config_path)
    return settings.model_copy(update={"output_dir": output_dir}) if output_dir else settings


def _execute(config: AppConfig, run_statistics: bool) -> Path:
    session = create_run_session(config.output_dir)
    output = None
    try:
        output = execute_research(config, session, run_statistics=run_statistics)
        typer.echo(json.dumps(output.summary, indent=2, default=str))
        typer.echo(f"Report: {output.run_dir / 'report' / 'report.md'}")
        return output.run_dir
    finally:
        session.close({"run_id": session.run_id, "summary": output.summary if output else None})


@app.command("config-check")
def config_check(
    config_path: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/default.yaml"),
) -> None:
    """Validate a YAML configuration and print its normalized settings."""
    settings = load_config(config_path)
    typer.echo(json.dumps(settings.model_dump(mode="json"), indent=2, default=str))


@app.command("run")
def run(
    config_path: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/default.yaml"),
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o")] = None,
    skip_statistics: Annotated[
        bool,
        typer.Option(
            "--skip-statistics", help="Skip bootstrap, permutation, and sensitivity passes."
        ),
    ] = False,
) -> None:
    """Execute one end-to-end research run and persist its artifacts."""
    _execute(_config(config_path, output_dir), run_statistics=not skip_statistics)


@app.command("run-all")
def run_all(
    config_path: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/default.yaml"),
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o")] = None,
    live: Annotated[
        bool, typer.Option("--live", help="Stream this run to the Live Lab server.")
    ] = False,
    skip_statistics: Annotated[bool, typer.Option("--skip-statistics")] = False,
) -> None:
    """Run the full configured experiment; `--live` is wired to the local event server."""
    if live:
        raise typer.BadParameter(
            "the Live Lab server is not available until the live phase is complete"
        )
    _execute(_config(config_path, output_dir), run_statistics=not skip_statistics)


@app.command("replay")
def replay(
    event_file: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    speed: Annotated[float, typer.Option("--speed", min=0.0)] = 4.0,
) -> None:
    """Replay a persisted JSONL event stream at wall-clock-scaled speed."""

    def display(event: EventEnvelope) -> None:
        typer.echo(json.dumps(event.model_dump(mode="json"), default=str))

    count = replay_events(event_file, display, speed=speed)
    typer.echo(f"Replayed {count} compatible events from {event_file}")


if __name__ == "__main__":
    app()
