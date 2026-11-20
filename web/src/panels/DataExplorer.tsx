import { useMemo, useState } from "react";
import { type ApiRows, numberAt, dateAt, filterRowsByRange } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { Plot } from "../components/Plot";
import { useRunData } from "../components/useRunData";
import { useLabStore } from "../store";

const EMPTY_TICKERS: string[] = [];

export default function DataExplorer({ help }: { help: () => void }) {
  const ticker = useLabStore((s) => s.ticker);
  const timeRange = useLabStore((s) => s.timeRange);
  const tickers = useLabStore((s) => s.runs.find((r) => r.run_id === s.runId)?.tickers ?? EMPTY_TICKERS);
  const activeTicker = ticker || tickers[0] || "SPY";
  const { data, error, loading } = useRunData<ApiRows>(`prices?ticker=${encodeURIComponent(activeTicker)}`);
  const { data: analysis } = useRunData<Record<string, any>>(`analysis?ticker=${encodeURIComponent(activeTicker)}`);
  const [view, setView] = useState("price");
  const rows = useMemo(() => filterRowsByRange(data?.rows ?? [], timeRange), [data?.rows, timeRange]);
  const traces = useMemo(() => {
    const x = rows.map(dateAt);
    if (view === "return") return [{ x, y: rows.map((r, i) => i === 0 ? null : Math.log((numberAt(r, "Close") ?? 1) / (numberAt(rows[i - 1], "Close") ?? 1))), type: "bar", name: "log return" }];
    if (view === "volume") return [{ x, y: rows.map((r) => numberAt(r, "Volume") ?? 0), type: "bar", name: "Volume", marker: { color: "#36c7d0" } }];
    if (view === "histogram") { const histogram = analysis?.return_histogram; const edges = histogram?.edges ?? []; const counts = histogram?.counts ?? []; return [{ x: counts.map((_: number, i: number) => (edges[i] + edges[i + 1]) / 2), y: counts, type: "bar", name: "Observed returns", marker: { color: "#36c7d0" } }, { x: histogram?.normal_x ?? [], y: histogram?.normal_density ?? [], type: "scatter", mode: "lines", name: "Normal reference", yaxis: "y2", line: { color: "#fb7185" } }]; }
    if (view === "qq") return [{ x: analysis?.qq?.normal ?? [], y: analysis?.qq?.empirical ?? [], type: "scatter", mode: "markers", name: "Return quantiles", marker: { color: "#36c7d0", size: 5 } }, { x: analysis?.qq?.normal ?? [], y: analysis?.qq?.normal ?? [], type: "scatter", mode: "lines", name: "Normal reference", line: { color: "#fb7185", dash: "dash" } }];
    if (view === "volatility") { const vol = analysis?.rolling_volatility?.rows ?? []; return [{ x: vol.map(dateAt), y: vol.map((r: Record<string, unknown>) => numberAt(r, "volatility") == null ? null : numberAt(r, "volatility")! * Math.sqrt(252)), type: "scatter", mode: "lines", name: "21-day annualized vol", line: { color: "#a78bfa" } }]; }
    if (view === "correlation") { const pairs = Object.entries(analysis?.return_correlation ?? {}) as [string, number | null][]; return [{ x: pairs.map((p) => p[0]), y: pairs.map((p) => p[1]), type: "bar", name: "Daily return correlation", marker: { color: "#a78bfa" } }]; }
    if (rows.length && ["Open", "High", "Low", "Close"].every((k) => k in rows[0])) return [{ x, open: rows.map((r) => numberAt(r, "Open")), high: rows.map((r) => numberAt(r, "High")), low: rows.map((r) => numberAt(r, "Low")), close: rows.map((r) => numberAt(r, "Close")), type: "candlestick", name: activeTicker }];
    return [{ x, y: rows.map((r) => numberAt(r, "Close", "close", "Adj Close")), type: "scatter", mode: "lines", name: `${activeTicker} adjusted close`, line: { color: "#36c7d0", width: 1.5 } }];
  }, [rows, view, activeTicker, analysis]);
  const adf = analysis?.adf;
  return <Panel title="Data Explorer" tag={activeTicker} onHelp={help}>
    <div className="panel-toolbar"><select value={activeTicker} onChange={(e) => useLabStore.getState().setTicker(e.target.value)}>{tickers.map((t) => <option key={t}>{t}</option>)}</select><select value={view} onChange={(e) => setView(e.target.value)}><option value="price">Adjusted OHLC</option><option value="volume">Volume</option><option value="return">Log returns</option><option value="histogram">Return histogram</option><option value="qq">Normal Q–Q</option><option value="volatility">Rolling volatility</option><option value="correlation">Return correlation</option><option value="adf">ADF stationarity</option><option value="quality">Data quality</option></select><span className="muted">{rows.length.toLocaleString()} sampled observations</span></div>
    <LoadingState loading={loading} error={error}>{view === "adf" ? <div className="analysis-result"><h3>Augmented Dickey–Fuller test</h3><div className="stats-grid three"><div className="stat-card"><div className="stat-label">Adjusted price p-value</div><div className="stat-value">{typeof adf?.p_value === "number" ? adf.p_value.toPrecision(3) : "—"}</div></div><div className="stat-card"><div className="stat-label">Return p-value</div><div className="stat-value">{typeof adf?.return_p_value === "number" ? adf.return_p_value.toPrecision(3) : "—"}</div></div><div className="stat-card"><div className="stat-label">ADF lags</div><div className="stat-value">{adf?.lags ?? "—"}</div></div></div><p className="muted">The null is a unit root. A small p-value rejects that null under the selected regression and lag rule; it is not a trading signal.</p></div> : view === "quality" ? <div className="analysis-result"><h3>Data quality checks</h3><div className="stats-grid three"><div className="stat-card"><div className="stat-label">Observations</div><div className="stat-value">{analysis?.observations ?? rows.length}</div></div><div className="stat-card"><div className="stat-label">Quality issues</div><div className="stat-value">{analysis?.quality_issue_count ?? "—"}</div></div><div className="stat-card"><div className="stat-label">Return excess kurtosis</div><div className="stat-value">{typeof analysis?.return_excess_kurtosis === "number" ? analysis.return_excess_kurtosis.toFixed(2) : "—"}</div></div></div></div> : <Plot data={traces} title={`${activeTicker} · ${view === "price" ? "adjusted daily data" : view}`} height={285}/>}</LoadingState>
    <div className="quality-row">Source: cached adjusted Yahoo Finance history · run data fingerprints and all quality issues are persisted in provenance.</div>
  </Panel>;
}
