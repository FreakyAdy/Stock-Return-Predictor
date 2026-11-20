"""Lightweight research and learning interface backed by the shared pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from srp.config import load_config
from srp.pipeline import execute_research
from srp.reporting.session import create_run_session


def _run_directories(root: Path) -> list[Path]:
    return (
        sorted(
            (
                path
                for path in root.iterdir()
                if path.is_dir() and (path / "summary.json").is_file()
            ),
            reverse=True,
        )
        if root.is_dir()
        else []
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> None:
    st.set_page_config(page_title="Stock Return Predictor", page_icon="📈", layout="wide")
    st.title("Stock Return Predictor")
    st.caption("Leakage-aware research, saved-run review, and learning notes")
    run_root = Path("runs")
    run_root.mkdir(parents=True, exist_ok=True)
    research_tab, saved_tab, learn_tab = st.tabs(
        ["Research run", "Saved results", "Learning notes"]
    )

    with research_tab:
        configs = sorted(Path("configs").glob("*.yaml"))
        config_path = st.selectbox(
            "Validated configuration", configs, format_func=lambda path: str(path)
        )
        if config_path:
            st.code(config_path.read_text(encoding="utf-8"), language="yaml")
            if st.button("Run full analysis", type="primary"):
                try:
                    config = load_config(config_path)
                    session = create_run_session(config.output_dir)
                    output = None
                    with st.status(
                        "Running configured walk-forward research…", expanded=True
                    ) as status:
                        try:
                            output = execute_research(config, session, run_statistics=True)
                            status.update(label="Research complete", state="complete")
                        finally:
                            session.close(
                                {
                                    "run_id": session.run_id,
                                    "summary": output.summary if output else None,
                                }
                            )
                    if output:
                        st.success(f"Saved run {output.run_id}")
                        st.json(output.summary)
                        st.markdown(output.summary.get("run_dir", ""))
                        report = (output.run_dir / "report" / "report.md").read_text(
                            encoding="utf-8"
                        )
                        st.markdown(report)
                except Exception as exc:
                    st.error(f"Research run failed: {type(exc).__name__}: {exc}")
                    st.exception(exc)
        st.info("The experiment uses adjusted history and writes a new immutable run directory.")

    with saved_tab:
        directories = _run_directories(run_root)
        if not directories:
            st.info("No completed run artifacts have been saved yet.")
        else:
            labels = {path.name: path for path in directories}
            selected = st.selectbox("Saved run", list(labels))
            directory = labels[selected]
            summary = _read_json(directory / "summary.json")
            manifest = _read_json(directory / "manifest.json")
            left, middle, right = st.columns(3)
            metrics = summary.get("portfolio_metrics", {})
            left.metric("Net Sharpe", f"{metrics.get('sharpe', '—')}")
            middle.metric(
                "CAGR",
                f"{float(metrics['cagr']):.1%}"
                if isinstance(metrics.get("cagr"), (int, float))
                else "—",
            )
            right.metric(
                "Maximum drawdown",
                f"{float(metrics['max_drawdown']):.1%}"
                if isinstance(metrics.get("max_drawdown"), (int, float))
                else "—",
            )
            st.json({"summary": summary, "manifest": manifest})
            report_path = directory / "report" / "report.md"
            if report_path.is_file():
                st.markdown(report_path.read_text(encoding="utf-8"))
            st.caption(f"Artifacts: {directory.resolve()}")

    with learn_tab:
        notes_root = Path("docs/learn")
        notes = sorted(
            path
            for path in notes_root.glob("*.md")
            if path.name not in {"BUILD_LOG.md", "FORMULAS.md", "GLOSSARY.md"}
        )
        if notes:
            note = st.selectbox(
                "Concept note", notes, format_func=lambda path: path.stem.replace("_", " ")
            )
            st.markdown(note.read_text(encoding="utf-8"))
        st.markdown("[Open the local real-time Live Lab](http://127.0.0.1:8765)")


if __name__ == "__main__":
    main()
