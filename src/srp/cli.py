"""CLI entry points for validated stock-return research runs and event replay."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Annotated

import typer

from srp.config import AppConfig, load_config
from srp.events.replay import replay_events
from srp.events.schema import EventEnvelope
from srp.events.typescript import check_typescript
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
    """Run the full configured experiment and optionally show it in the Live Lab."""
    config = _config(config_path, output_dir)
    if not live:
        _execute(config, run_statistics=not skip_statistics)
        return
    import uvicorn

    from srp.live.server import create_live_app

    live_app = create_live_app(config.output_dir, web_dist=Path("web/dist"))
    server = uvicorn.Server(
        uvicorn.Config(live_app, host="127.0.0.1", port=8765, log_level="warning")
    )
    server_thread = threading.Thread(target=server.run, name="srp-live-api", daemon=True)
    server_thread.start()
    typer.echo("Live Lab: http://127.0.0.1:8765")
    session = create_run_session(config.output_dir, hub=live_app.state.hub)
    output = None
    try:
        output = execute_research(config, session, run_statistics=not skip_statistics)
        typer.echo(json.dumps(output.summary, indent=2, default=str))
        typer.echo(f"Report: {output.run_dir / 'report' / 'report.md'}")
    finally:
        session.close({"run_id": session.run_id, "summary": output.summary if output else None})
        server.should_exit = True
        server_thread.join(timeout=10)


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


@app.command("live")
def live(
    host: Annotated[str, typer.Option(help="The local API binds to loopback only.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1024, max=65535)] = 8765,
    run_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    web_dist: Annotated[Path, typer.Option("--web-dist")] = Path("web/dist"),
) -> None:
    """Serve the local-only Live Lab dashboard and saved run artifacts."""
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise typer.BadParameter("Live Lab must bind to a loopback address")
    import uvicorn

    from srp.live.server import create_live_app

    uvicorn.run(create_live_app(run_dir, web_dist=web_dist), host=host, port=port, log_level="info")


@app.command("types")
def types(
    check: Annotated[
        bool, typer.Option("--check", help="Fail when generated TypeScript types are stale.")
    ] = False,
) -> None:
    """Generate or verify the frontend event contract from the Pydantic schema."""
    destination = Path("web/src/types/events.ts")
    if check:
        if not check_typescript(destination):
            raise typer.Exit(code=1)
        typer.echo(f"Generated TypeScript event types are current: {destination}")
        return
    from srp.events.typescript import typescript_source

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(typescript_source(), encoding="utf-8")
    typer.echo(f"Generated TypeScript event types: {destination}")


if __name__ == "__main__":
    app()
