import { useEffect, useMemo, useState } from "react";
import { api, dateAt, numberAt } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { MiniStat } from "../components/MiniStat";
import { Plot } from "../components/Plot";
import { useLabStore } from "../store";

type MarketState = { enabled?: boolean; status?: string; ticker?: string; last_price?: number; last_update?: string; stale_seconds?: number; latest_prediction?: Record<string, unknown>; forward_observations?: number; error?: string };
type LedgerRow = { kind: string; ticker?: string; timestamp?: string; prediction_timestamp?: string; outcome_timestamp?: string; predicted_return?: number; realized_return?: number; prediction_id?: string };
const DEFAULT_TICKERS = ["SPY"];
export default function MarketMode({ help }: { help: () => void }) {
  const [state, setState] = useState<MarketState | null>(null); const [error, setError] = useState("");
  const [ledger, setLedger] = useState<LedgerRow[]>([]); const [busy, setBusy] = useState(false);
  const availableTickers = useLabStore((s) => s.runs.find((r) => r.run_id === s.runId)?.tickers ?? DEFAULT_TICKERS);
  const tickers = useMemo(() => availableTickers.filter((t) => t !== "^VIX"), [availableTickers]);
  const [ticker, setTicker] = useState(tickers[0] ?? "SPY");
  useEffect(() => { if (!tickers.includes(ticker)) setTicker(tickers[0] ?? "SPY"); }, [tickers, ticker]);
  useEffect(() => { let alive = true; const refresh = () => { void api<MarketState>("/api/market/state").then((x) => { if (alive) { setState(x); setError(""); } }).catch((e: unknown) => { if (alive) setError(String(e)); }); void api<LedgerRow[]>("/api/market/ledger?limit=2000").then((x) => { if (alive) setLedger(x); }).catch(() => undefined); }; refresh(); const timer = window.setInterval(refresh, 5000); return () => { alive = false; window.clearInterval(timer); }; }, []);
  async function toggleObserver() {
    setBusy(true); setError("");
    try {
      if (state?.enabled) await api("/api/market/stop", { method: "POST" });
      else await api("/api/market/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticker, poll_seconds: 300, retrain_sessions: 21 }) });
      const next = await api<MarketState>("/api/market/state"); setState(next);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }
  const prediction = state?.latest_prediction ?? {};
  const outcomes = ledger.filter((row) => row.kind === "outcome"); const forecasts = ledger.filter((row) => row.kind === "prediction");
  const forecastMap = new Map(forecasts.map((row) => [row.prediction_id, row]));
  const chart = useMemo(() => [{ x: outcomes.map((row) => row.outcome_timestamp ?? ""), y: outcomes.map((row) => numberAt(row, "realized_return")), type: "bar", name: "Realized next-session return", marker: { color: "#42d392" } }, { x: forecasts.map(dateAt), y: forecasts.map((row) => numberAt(row, "predicted_return")), type: "scatter", mode: "markers", name: "Recorded forecast", marker: { color: "#f1b84b", size: 7 } }], [outcomes, forecasts]);
  const correct = outcomes.filter((row) => { const p = forecastMap.get(row.prediction_id); return p && ((Number(p.predicted_return) > 0) === (Number(row.realized_return) > 0)); }).length;
  return <Panel title="Live Market" tag="paper only · no orders" onHelp={help}><LoadingState loading={!state && !error} error={error}><div className="live-banner">LIVE MARKET VIEW — PAPER OBSERVATION ONLY. NO BROKER CONNECTION OR ORDER SUBMISSION.</div><div className="panel-toolbar"><select aria-label="Live ticker" disabled={Boolean(state?.enabled)} value={ticker} onChange={(e) => setTicker(e.target.value)}>{tickers.map((t) => <option key={t}>{t}</option>)}</select><button className="small-button" disabled={busy} onClick={() => void toggleObserver()}>{busy ? "Working…" : state?.enabled ? "Stop observer" : "Start paper observer · 5 min poll"}</button><span className="muted">NYSE schedule · 21-session retrain · daily bars · append-only outcomes</span></div><div className="stats-grid three"><MiniStat label="Mode" value={state?.status ?? "stopped"}/><MiniStat label="Ticker" value={state?.ticker ?? ticker}/><MiniStat label="Last price" value={state?.last_price?.toFixed(2) ?? "—"}/></div><div className="stats-grid three"><MiniStat label="Forecast" value={typeof prediction.predicted_return === "number" ? (prediction.predicted_return * 100).toFixed(3) : null} suffix="%"/><MiniStat label="P(up)" value={typeof prediction.probability_up === "number" ? (prediction.probability_up * 100).toFixed(1) : null} suffix="%"/><MiniStat label="Forward hit rate" value={outcomes.length ? (correct / outcomes.length * 100).toFixed(1) : null} suffix="%"/></div><Plot data={chart} title="Live forecasts against resolved next-session outcomes" height={175}/><p className="muted">{outcomes.length} resolved outcomes from {forecasts.length} append-only predictions · each forecast is resolved with the configured next-session return label. Staleness: {state?.stale_seconds == null ? "—" : `${Math.round(state.stale_seconds / 3600)} hours`}.</p>{state?.error && <div className="error-card">{state.error}</div>}</LoadingState></Panel>;
}
