import { useMemo } from "react";
import { type ApiRows, dateAt, numberAt } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { Plot } from "../components/Plot";
import { useRunData } from "../components/useRunData";

export default function ModelRace({ help }: { help: () => void }) {
  const { data, error, loading } = useRunData<ApiRows>("model-race");
  const rows = data?.rows ?? [];
  const models = [...new Set(rows.map((r) => String(r.model ?? "")))].filter(Boolean);
  const chart = useMemo(() => models.map((model, i) => {
    const sample = rows.filter((r) => r.model === model);
    return { x: sample.map(dateAt), y: sample.map((r) => numberAt(r, "equity", "equity_curve")), type: "scatter", mode: "lines", name: model, line: { width: 1.6, color: ["#36c7d0", "#a78bfa", "#42d392", "#f1b84b", "#fb7185"][i % 5] } };
  }), [rows, models]);
  return <Panel title="Model Race" tag={models.length ? `${models.length} OOS models` : "not available"} onHelp={help}>
    <LoadingState loading={loading} error={error}>
      <Plot data={chart} title="Out-of-sample cumulative net equity" height={230}/>
      <div className="table-scroll"><table className="compact-table"><thead><tr><th>Model</th><th>Sharpe</th><th>CAGR</th><th>Drawdown</th><th>OOS rows</th></tr></thead><tbody>
        {models.map((model) => {
          const row = rows.find((r) => r.model === model) ?? {};
          const cagr = numberAt(row, "cagr"); const drawdown = numberAt(row, "max_drawdown");
          return <tr key={model}><td>{model}</td><td>{numberAt(row, "sharpe")?.toFixed(2) ?? "—"}</td><td>{cagr == null ? "—" : (cagr * 100).toFixed(1)}%</td><td>{drawdown == null ? "—" : (drawdown * 100).toFixed(1)}%</td><td>{numberAt(row, "observations") ?? rows.filter((r) => r.model === model).length}</td></tr>;
        })}
      </tbody></table></div>
      {!rows.length && <p className="muted">Model race artifact is produced by the configured cross-model walk-forward comparison. It has not been written for this run.</p>}
    </LoadingState>
  </Panel>;
}
