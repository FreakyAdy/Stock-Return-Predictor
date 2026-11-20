"""Validated event envelope and event-name contract. Concept: docs/learn/13_visualization.md#event-schema"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

CURRENT_SCHEMA_VERSION = 1


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    RUN_FINISHED = "run_finished"
    RUN_FAILED = "run_failed"
    STAGE_STARTED = "stage_started"
    STAGE_PROGRESS = "stage_progress"
    STAGE_FINISHED = "stage_finished"
    LOG_LINE = "log_line"
    RESOURCE_SAMPLE = "resource_sample"
    TICKER_DOWNLOADED = "ticker_downloaded"
    VALIDATION_ISSUE = "validation_issue"
    FEATURE_BATCH_COMPUTED = "feature_batch_computed"
    FOLD_STARTED = "fold_started"
    TREE_PROGRESS = "tree_progress"
    EPOCH_END = "epoch_end"
    EARLY_STOP_TRIGGERED = "early_stop_triggered"
    FOLD_FINISHED = "fold_finished"
    PREDICTION_BATCH = "prediction_batch"
    BACKTEST_STEP = "backtest_step"
    METRICS_UPDATE = "metrics_update"
    MC_PROGRESS = "mc_progress"
    MC_PATH_BATCH = "mc_path_batch"
    NULL_SAMPLE = "null_sample"
    SENSITIVITY_CELL = "sensitivity_cell"
    LIVE_TICK = "live_tick"
    LIVE_PREDICTION = "live_prediction"
    LIVE_OUTCOME = "live_outcome"
    SNAPSHOT = "snapshot"


CRITICAL_EVENT_TYPES = frozenset(
    {
        EventType.RUN_STARTED,
        EventType.RUN_FINISHED,
        EventType.RUN_FAILED,
        EventType.STAGE_STARTED,
        EventType.STAGE_FINISHED,
        EventType.TICKER_DOWNLOADED,
        EventType.VALIDATION_ISSUE,
        EventType.FEATURE_BATCH_COMPUTED,
        EventType.FOLD_STARTED,
        EventType.FOLD_FINISHED,
        EventType.PREDICTION_BATCH,
        EventType.METRICS_UPDATE,
        EventType.SENSITIVITY_CELL,
        EventType.LIVE_PREDICTION,
        EventType.LIVE_OUTCOME,
    }
)


class EventEnvelope(BaseModel):
    """One timestamped, versioned event emitted by the research pipeline."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: int = Field(default=CURRENT_SCHEMA_VERSION, ge=1)
    type: EventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_id: str = Field(min_length=1)
    stage: str = Field(default="pipeline", min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    sequence: int | None = Field(default=None, ge=1)

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


def parse_event(raw: dict[str, Any]) -> EventEnvelope | None:
    """Parse compatible events and safely ignore unknown future versions/types.

    Existing v1 events remain readable when new optional payload keys appear. A future
    envelope version or event name is skipped by replay, never misinterpreted.
    """
    version = raw.get("schema_version", CURRENT_SCHEMA_VERSION)
    if isinstance(version, int) and version > CURRENT_SCHEMA_VERSION:
        return None
    try:
        return EventEnvelope.model_validate(raw)
    except ValueError as exc:
        if "type" in raw and str(raw["type"]) not in {event.value for event in EventType}:
            return None
        raise ValueError(f"invalid event envelope: {exc}") from exc
