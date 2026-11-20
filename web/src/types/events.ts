/* eslint-disable */
// Generated from `src/srp/events/schema.py`; run `srp types --check` in CI.

export type EventType =
  | "run_started"
  | "run_finished"
  | "run_failed"
  | "stage_started"
  | "stage_progress"
  | "stage_finished"
  | "log_line"
  | "resource_sample"
  | "ticker_downloaded"
  | "validation_issue"
  | "feature_batch_computed"
  | "fold_started"
  | "tree_progress"
  | "epoch_end"
  | "early_stop_triggered"
  | "fold_finished"
  | "prediction_batch"
  | "backtest_step"
  | "metrics_update"
  | "mc_progress"
  | "mc_path_batch"
  | "null_sample"
  | "sensitivity_cell"
  | "live_tick"
  | "live_prediction"
  | "live_outcome"
  | "snapshot";

export interface EventPayloadMap {
  "run_started": {
    status?: string;
    tickers?: Array<string>;
    model?: string;
    run_dir?: string;
    error?: string;
    error_type?: string;
    portfolio_metrics?: Record<string, number>;
    [key: string]: unknown;
  };
  "run_finished": {
    status?: string;
    tickers?: Array<string>;
    model?: string;
    run_dir?: string;
    error?: string;
    error_type?: string;
    portfolio_metrics?: Record<string, number>;
    [key: string]: unknown;
  };
  "run_failed": {
    status?: string;
    tickers?: Array<string>;
    model?: string;
    run_dir?: string;
    error?: string;
    error_type?: string;
    portfolio_metrics?: Record<string, number>;
    [key: string]: unknown;
  };
  "stage_started": {
    elapsed_seconds?: number;
    completed?: number;
    total?: number;
    progress?: number;
    eta_seconds?: number;
    [key: string]: unknown;
  };
  "stage_progress": {
    elapsed_seconds?: number;
    completed?: number;
    total?: number;
    progress?: number;
    eta_seconds?: number;
    [key: string]: unknown;
  };
  "stage_finished": {
    elapsed_seconds?: number;
    completed?: number;
    total?: number;
    progress?: number;
    eta_seconds?: number;
    [key: string]: unknown;
  };
  "log_line": {
    level?: string;
    message?: string;
    [key: string]: unknown;
  };
  "resource_sample": {
    cpu_percent?: number;
    memory_percent?: number;
    memory_used_mb?: number;
    gpu_percent?: number;
    gpu_memory_used_mb?: number;
    [key: string]: unknown;
  };
  "ticker_downloaded": {
    ticker?: string;
    source?: string;
    rows?: number;
    first_date?: string;
    last_date?: string;
    [key: string]: unknown;
  };
  "validation_issue": {
    ticker?: string;
    code?: string;
    severity?: string;
    message?: string;
    date?: string;
    [key: string]: unknown;
  };
  "feature_batch_computed": {
    ticker?: string;
    rows?: number;
    feature_count?: number;
    feature_names?: Array<string>;
    latest_date?: string;
    latest_values?: Record<string, number>;
    [key: string]: unknown;
  };
  "fold_started": {
    ticker?: string;
    fold?: number;
    train_start?: string;
    train_end?: string;
    test_start?: string;
    test_end?: string;
    embargo?: number;
    n?: number;
    ic_spearman?: number;
    rmse?: number;
    directional_accuracy?: number;
    classification_accuracy?: number;
    [key: string]: unknown;
  };
  "fold_finished": {
    ticker?: string;
    fold?: number;
    train_start?: string;
    train_end?: string;
    test_start?: string;
    test_end?: string;
    embargo?: number;
    n?: number;
    ic_spearman?: number;
    rmse?: number;
    directional_accuracy?: number;
    classification_accuracy?: number;
    [key: string]: unknown;
  };
  "tree_progress": {
    ticker?: string;
    trees_built?: number;
    trees_total?: number;
    oob_score?: number;
    [key: string]: unknown;
  };
  "epoch_end": {
    ticker?: string;
    epoch?: number;
    train_loss?: number;
    validation_loss?: number;
    learning_rate?: number;
    gradient_norm?: number;
    [key: string]: unknown;
  };
  "early_stop_triggered": {
    ticker?: string;
    epoch?: number;
    train_loss?: number;
    validation_loss?: number;
    learning_rate?: number;
    gradient_norm?: number;
    [key: string]: unknown;
  };
  "prediction_batch": {
    ticker?: string;
    fold?: number;
    rows?: number;
    dates?: Array<string>;
    [key: string]: unknown;
  };
  "backtest_step": {
    ticker?: string;
    date?: string;
    position?: number;
    gross_return?: number;
    net_return?: number;
    equity?: number;
    cost?: number;
    [key: string]: unknown;
  };
  "metrics_update": {
    portfolio?: Record<string, number>;
    forecast?: Record<string, unknown>;
    [key: string]: unknown;
  };
  "mc_progress": {
    completed?: number;
    total?: number;
    batch?: number;
    running_mean_sharpe?: number;
    lower_sharpe?: number;
    upper_sharpe?: number;
    paths?: number;
    observations?: number;
    method?: string;
    fan_preview?: Array<Record<string, unknown>>;
    [key: string]: unknown;
  };
  "mc_path_batch": {
    completed?: number;
    total?: number;
    batch?: number;
    running_mean_sharpe?: number;
    lower_sharpe?: number;
    upper_sharpe?: number;
    paths?: number;
    observations?: number;
    method?: string;
    fan_preview?: Array<Record<string, unknown>>;
    [key: string]: unknown;
  };
  "null_sample": {
    completed?: number;
    total?: number;
    sharpe?: number;
    [key: string]: unknown;
  };
  "sensitivity_cell": {
    completed?: number;
    total?: number;
    refit_frequency?: number;
    total_cost_bps?: number;
    threshold?: number;
    sharpe?: number;
    cagr?: number;
    [key: string]: unknown;
  };
  "live_tick": {
    ticker?: string;
    price?: number;
    timestamp?: string;
    stale_seconds?: number;
    market_status?: string;
    [key: string]: unknown;
  };
  "live_prediction": {
    prediction_id?: string;
    ticker?: string;
    timestamp?: string;
    predicted_return?: number;
    probability_up?: number;
    position?: number;
    model_version?: string;
    status?: string;
    [key: string]: unknown;
  };
  "live_outcome": {
    prediction_id?: string;
    ticker?: string;
    prediction_timestamp?: string;
    outcome_timestamp?: string;
    realized_return?: number;
    direction_correct?: boolean;
    [key: string]: unknown;
  };
  "snapshot": {
    [key: string]: unknown;
  };
}

export interface EventEnvelopeBase {
  schema_version: number;
  timestamp: string;
  run_id: string;
  stage: string;
  sequence: number | null;
}

export type PipelineEvent = {
  [K in EventType]: EventEnvelopeBase & {
    type: K;
    payload: EventPayloadMap[K];
  };
}[EventType];
