export type RunStateSnapshot = {
  run_id: string;
  status: string;
  stage: string;
  started_at?: string | null;
  finished_at?: string | null;
  error?: Record<string, unknown> | null;
  config?: Record<string, unknown>;
  stage_status?: Record<string, Record<string, unknown>>;
  folds?: Record<string, Record<string, unknown>>;
  latest_metrics?: Record<string, unknown>;
  resources?: Record<string, unknown>[];
  logs?: Record<string, unknown>[];
  epoch_events?: Record<string, unknown>[];
  tree_progress?: Record<string, Record<string, unknown>>;
  sequence?: number;
};
