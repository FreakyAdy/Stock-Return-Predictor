"""Validated event envelope and event-name contract.

Concept: docs/learn/13_visualization.md#versioned-event-schema
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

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


class PayloadModel(BaseModel):
    """Typed event payload base; optional additions remain forward compatible."""

    model_config = ConfigDict(extra="allow")


class RunPayload(PayloadModel):
    status: str | None = None
    tickers: list[str] | None = None
    model: str | None = None
    run_dir: str | None = None
    error: str | None = None
    error_type: str | None = None
    portfolio_metrics: dict[str, float | int | None] | None = None


class StagePayload(PayloadModel):
    elapsed_seconds: float | None = Field(default=None, ge=0)
    completed: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    progress: float | None = Field(default=None, ge=0, le=1)
    eta_seconds: float | None = Field(default=None, ge=0)


class LogPayload(PayloadModel):
    level: str = "INFO"
    message: str = ""


class ResourcePayload(PayloadModel):
    cpu_percent: float | None = Field(default=None, ge=0)
    memory_percent: float | None = Field(default=None, ge=0, le=100)
    memory_used_mb: float | None = Field(default=None, ge=0)
    gpu_percent: float | None = Field(default=None, ge=0, le=100)
    gpu_memory_used_mb: float | None = Field(default=None, ge=0)


class TickerPayload(PayloadModel):
    ticker: str | None = None
    source: str | None = None
    rows: int | None = Field(default=None, ge=0)
    first_date: str | None = None
    last_date: str | None = None


class ValidationPayload(PayloadModel):
    ticker: str | None = None
    code: str | None = None
    severity: str | None = None
    message: str | None = None
    date: str | None = None


class FeaturePayload(PayloadModel):
    ticker: str | None = None
    rows: int | None = Field(default=None, ge=0)
    feature_count: int | None = Field(default=None, ge=0)
    feature_names: list[str] | None = None
    latest_date: str | None = None
    latest_values: dict[str, float | int | None] | None = None


class FoldPayload(PayloadModel):
    ticker: str | None = None
    fold: int | None = Field(default=None, ge=1)
    train_start: str | None = None
    train_end: str | None = None
    test_start: str | None = None
    test_end: str | None = None
    embargo: int | None = Field(default=None, ge=0)
    n: int | None = Field(default=None, ge=0)
    ic_spearman: float | None = None
    rmse: float | None = Field(default=None, ge=0)
    directional_accuracy: float | None = Field(default=None, ge=0, le=1)
    classification_accuracy: float | None = Field(default=None, ge=0, le=1)


class TreePayload(PayloadModel):
    ticker: str | None = None
    trees_built: int | None = Field(default=None, ge=0)
    trees_total: int | None = Field(default=None, ge=1)
    oob_score: float | None = None


class EpochPayload(PayloadModel):
    ticker: str | None = None
    epoch: int | None = Field(default=None, ge=0)
    train_loss: float | None = None
    validation_loss: float | None = None
    learning_rate: float | None = None
    gradient_norm: float | None = None


class PredictionPayload(PayloadModel):
    ticker: str | None = None
    fold: int | None = Field(default=None, ge=1)
    rows: int | None = Field(default=None, ge=0)
    dates: list[str] | None = None


class BacktestPayload(PayloadModel):
    ticker: str | None = None
    date: str | None = None
    position: float | None = None
    gross_return: float | None = None
    net_return: float | None = None
    equity: float | None = Field(default=None, gt=0)
    cost: float | None = Field(default=None, ge=0)


class MetricsPayload(PayloadModel):
    portfolio: dict[str, float | int | None] | None = None
    forecast: dict[str, object] | None = None


class MonteCarloPayload(PayloadModel):
    completed: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    batch: int | None = Field(default=None, ge=0)
    running_mean_sharpe: float | None = None
    lower_sharpe: float | None = None
    upper_sharpe: float | None = None
    paths: int | None = Field(default=None, ge=0)
    observations: int | None = Field(default=None, ge=0)
    method: str | None = None
    fan_preview: list[dict[str, object]] | None = None


class NullPayload(PayloadModel):
    completed: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    sharpe: float | None = None


class SensitivityPayload(PayloadModel):
    completed: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    refit_frequency: int | None = Field(default=None, ge=1)
    total_cost_bps: float | None = Field(default=None, ge=0)
    threshold: float | None = Field(default=None, ge=0)
    sharpe: float | None = None
    cagr: float | None = None


class LiveTickPayload(PayloadModel):
    ticker: str | None = None
    price: float | None = Field(default=None, gt=0)
    timestamp: str | None = None
    stale_seconds: float | None = Field(default=None, ge=0)
    market_status: str | None = None


class LivePredictionPayload(PayloadModel):
    prediction_id: str | None = None
    ticker: str | None = None
    timestamp: str | None = None
    predicted_return: float | None = None
    probability_up: float | None = Field(default=None, ge=0, le=1)
    position: float | None = None
    model_version: str | None = None
    status: str | None = None


class LiveOutcomePayload(PayloadModel):
    prediction_id: str | None = None
    ticker: str | None = None
    prediction_timestamp: str | None = None
    outcome_timestamp: str | None = None
    realized_return: float | None = None
    direction_correct: bool | None = None


EVENT_PAYLOAD_MODELS: dict[EventType, type[PayloadModel]] = {
    EventType.RUN_STARTED: RunPayload,
    EventType.RUN_FINISHED: RunPayload,
    EventType.RUN_FAILED: RunPayload,
    EventType.STAGE_STARTED: StagePayload,
    EventType.STAGE_PROGRESS: StagePayload,
    EventType.STAGE_FINISHED: StagePayload,
    EventType.LOG_LINE: LogPayload,
    EventType.RESOURCE_SAMPLE: ResourcePayload,
    EventType.TICKER_DOWNLOADED: TickerPayload,
    EventType.VALIDATION_ISSUE: ValidationPayload,
    EventType.FEATURE_BATCH_COMPUTED: FeaturePayload,
    EventType.FOLD_STARTED: FoldPayload,
    EventType.FOLD_FINISHED: FoldPayload,
    EventType.TREE_PROGRESS: TreePayload,
    EventType.EPOCH_END: EpochPayload,
    EventType.EARLY_STOP_TRIGGERED: EpochPayload,
    EventType.PREDICTION_BATCH: PredictionPayload,
    EventType.BACKTEST_STEP: BacktestPayload,
    EventType.METRICS_UPDATE: MetricsPayload,
    EventType.MC_PROGRESS: MonteCarloPayload,
    EventType.MC_PATH_BATCH: MonteCarloPayload,
    EventType.NULL_SAMPLE: NullPayload,
    EventType.SENSITIVITY_CELL: SensitivityPayload,
    EventType.LIVE_TICK: LiveTickPayload,
    EventType.LIVE_PREDICTION: LivePredictionPayload,
    EventType.LIVE_OUTCOME: LiveOutcomePayload,
    EventType.SNAPSHOT: PayloadModel,
}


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
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str = Field(min_length=1)
    stage: str = Field(default="pipeline", min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    sequence: int | None = Field(default=None, ge=1)

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @field_validator("payload", mode="before")
    @classmethod
    def validate_typed_payload(cls, value: object, info: ValidationInfo) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("payload must be an object")
        event_type = info.data.get("type")
        model = (
            EVENT_PAYLOAD_MODELS.get(event_type, PayloadModel)
            if isinstance(event_type, EventType)
            else PayloadModel
        )
        validated = model.model_validate(value)
        return validated.model_dump(exclude_none=True)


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
