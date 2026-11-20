import { useMemo, useState } from "react";
import { type ApiRows, dateAt, numberAt, filterRowsByRange } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { Plot } from "../components/Plot";
import { useRunData } from "../components/useRunData";
import { useLabStore } from "../store";

type Mode = "series" | "drift" | "ic" | "correlation" | "importance";

function correlation(left: number[], right: number[]): number | null {
  const pairs = left.map((x, i) => [x, right[i]] as const).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  if (pairs.length < 5) return null;
  const mx = pairs.reduce((sum, pair) => sum + pair[0], 0) / pairs.length;
  const my = pairs.reduce((sum, pair) => sum + pair[1], 0) / pairs.length;
  const covariance = pairs.reduce((sum, pair) => sum + (pair[0] - mx) * (pair[1] - my), 0);
  const scale = Math.sqrt(pairs.reduce((sum, pair) => sum + (pair[0] - mx) ** 2, 0) * pairs.reduce((sum, pair) => sum + (pair[1] - my) ** 2, 0));
  return scale ? covariance / scale : null;
}

export default function FeatureLab({ help }: { help: () => void }) {
  const ticker = useLabStore((s) => s.ticker || s.runs.find((r) => r.run_id === s.runId)?.tickers[0] || "SPY");
  const timeRange = useLabStore((s) => s.timeRange);
  const { data, error, loading } = useRunData<ApiRows & { features?: string[] }>(`features?ticker=${encodeURIComponent(ticker)}&points=3000`);
  const { data: predictions } = useRunData<ApiRows>(`predictions?ticker=${encodeURIComponent(ticker)}&points=5000`);
  const { data: importance } = useRunData<ApiRows>(`feature-importance?ticker=${encodeURIComponent(ticker)}`);
  const [feature, setFeature] = useState(""); const [mode, setMode] = useState<Mode>("series");
  const rows = useMemo(() => filterRowsByRange(data?.rows ?? [], timeRange), [data?.rows, timeRange]); const features = (data?.features ?? []).filter((name) => name !== "target_return");
  const active = features.includes(feature) ? feature : features.find((f) => f === "ret_lag_1") ?? features[0] ?? "";
  const predictionRows = predictions?.rows ?? [];
  const oosDates = new Set(predictionRows.map(dateAt));
  const firstOos = [...oosDates].sort()[0] ?? "9999";
  const trace = useMemo(() => {
    if (mode === "importance") {
      const dataRows = importance?.rows ?? [];
      return [{ x: dataRows.map((r) => String(r.feature)), y: dataRows.map((r) => numberAt(r, "importance")), type: "bar", name: "Permutation importance", marker: { color: "#a78bfa" } }];
    }
    if (mode === "drift") {
      const train = rows.filter((r) => dateAt(r) < firstOos).map((r) => numberAt(r, active)).filter((v): v is number => v != null);
      const test = rows.filter((r) => dateAt(r) >= firstOos).map((r) => numberAt(r, active)).filter((v): v is number => v != null);
      const mean = (values: number[]) => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
      return [{ x: ["Train", "Out of sample"], y: [mean(train), mean(test)], type: "bar", name: `${active} mean`, marker: { color: ["#91a4ba", "#36c7d0"] } }];
    }
    if (mode === "ic") {
      const selected = rows.filter((row) => oosDates.has(dateAt(row)));
      const window = 60;
      const xs: string[] = []; const ys: (number | null)[] = [];
      for (let i = window; i <= selected.length; i += Math.max(1, Math.floor(window / 4))) {
        const subset = selected.slice(i - window, i);
        const score = correlation(subset.map((r) => numberAt(r, active) ?? NaN), subset.map((r) => numberAt(r, "target_return") ?? NaN));
        xs.push(dateAt(subset.at(-1) ?? {})); ys.push(score);
      }
      return [{ x: xs, y: ys, type: "scatter", mode: "lines", name: "60-session rolling Pearson IC", line: { color: "#42d392" } }];
    }
    if (mode === "correlation") {
      const chosen = features.slice(0, 12);
      const values = chosen.map((name) => rows.filter((row) => oosDates.has(dateAt(row))).map((row) => numberAt(row, name) ?? NaN));
      return [{ x: chosen, y: chosen, z: chosen.map((_, i) => chosen.map((__, j) => correlation(values[i], values[j]))), type: "heatmap", zmin: -1, zmax: 1, colorscale: "RdBu", reversescale: true, colorbar: { title: { text: "ρ" } } }];
    }
    return [{ x: rows.map(dateAt), y: rows.map((row) => numberAt(row, active)), name: active, type: "scatter", mode: "lines", line: { color: "#a78bfa", width: 1.3 } }];
  }, [rows, active, mode, firstOos, oosDates, features, importance]);
  return <Panel title="Feature Lab" tag={ticker} onHelp={help}>
    <div className="panel-toolbar"><select value={active} onChange={(e) => setFeature(e.target.value)}>{features.map((name) => <option key={name}>{name}</option>)}</select><select value={mode} onChange={(e) => setMode(e.target.value as Mode)}><option value="series">Feature series</option><option value="drift">Train/test drift</option><option value="ic">Rolling OOS IC</option><option value="correlation">OOS correlation matrix</option><option value="importance">Permutation importance</option></select><span className="muted">OOS dates are linked to forecast rows</span></div>
    <LoadingState loading={loading} error={error}><Plot data={trace} title={mode === "ic" ? "Feature vs forward-return rolling correlation · OOS only" : mode === "correlation" ? "Out-of-sample feature correlation · first 12 features" : mode === "importance" ? "Walk-forward permutation importance" : mode === "drift" ? "Training vs held-out feature mean" : active}/><div className="table-scroll feature-chips">{features.slice(0, 30).map((name) => <button key={name} className={`chip ${name === active ? "selected" : ""}`} onClick={() => setFeature(name)}>{name}</button>)}</div></LoadingState>
  </Panel>;
}

