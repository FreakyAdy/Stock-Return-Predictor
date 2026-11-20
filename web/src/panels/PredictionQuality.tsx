import { useMemo } from "react";
import { type ApiRows, numberAt } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { Plot } from "../components/Plot";
import { MiniStat } from "../components/MiniStat";
import { useRunData } from "../components/useRunData";

export default function PredictionQuality({ help }: { help: () => void }) {
  const { data, error, loading } = useRunData<ApiRows>("predictions?points=10000");
  const rows = data?.rows ?? [];
  const trace = useMemo(() => [{ x: rows.map((r) => numberAt(r, "prediction")), y: rows.map((r) => numberAt(r, "actual_return")), type: "scattergl", mode: "markers", name: "OOS observations", marker: { color: "#36c7d0", size: 4, opacity: 0.5 } }, { x: [-.1, .1], y: [-.1, .1], type: "scatter", mode: "lines", name: "perfect forecast", line: { color: "#fb7185", dash: "dash" } }], [rows]);
  return <Panel title="Prediction Quality" tag={`${rows.length.toLocaleString()} OOS rows`} onHelp={help}><LoadingState loading={loading} error={error}><div className="stats-grid three"><MiniStat label="OOS rows" value={rows.length}/><MiniStat label="Mean forecast" value={rows.length ? (rows.reduce((s, r) => s + (numberAt(r, "prediction") ?? 0), 0) / rows.length * 100).toFixed(3) : null} suffix="%"/><MiniStat label="Mean realized" value={rows.length ? (rows.reduce((s, r) => s + (numberAt(r, "actual_return") ?? 0), 0) / rows.length * 100).toFixed(3) : null} suffix="%"/></div><Plot data={trace} title="Predicted vs realized log return · scattergl" height={238}/><p className="muted">Only held-out forecast rows are displayed. Calibration and regime metrics are computed from these observations.</p></LoadingState></Panel>;
}
