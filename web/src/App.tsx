import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, BookOpen, Download, Moon, Play, RefreshCw, Sun, RotateCcw } from "lucide-react";
import GridLayout, { useContainerWidth, verticalCompactor, type Layout } from "react-grid-layout";
import { api, getArtifactText, type RunSummary } from "./api";
import { useLabStore } from "./store";
import type { PipelineEvent } from "./types/events";
import type { RunStateSnapshot } from "./types/state";
import "./styles.css";

const ControlRoom = lazy(() => import("./panels/ControlRoom"));
const DataExplorer = lazy(() => import("./panels/DataExplorer"));
const FeatureLab = lazy(() => import("./panels/FeatureLab"));
const WalkForward = lazy(() => import("./panels/WalkForward"));
const TrainingMonitor = lazy(() => import("./panels/TrainingMonitor"));
const PredictionQuality = lazy(() => import("./panels/PredictionQuality"));
const BacktestReplay = lazy(() => import("./panels/BacktestReplay"));
const MonteCarlo = lazy(() => import("./panels/MonteCarlo"));
const Significance = lazy(() => import("./panels/Significance"));
const ModelRace = lazy(() => import("./panels/ModelRace"));
const MarketMode = lazy(() => import("./panels/MarketMode"));

const panelSpec = [
  { id: "control", title: "Control Room", x: 0, y: 0, w: 6, h: 8, component: ControlRoom },
  { id: "data", title: "Data Explorer", x: 6, y: 0, w: 6, h: 8, component: DataExplorer },
  { id: "features", title: "Feature Lab", x: 0, y: 8, w: 6, h: 8, component: FeatureLab },
  { id: "walk", title: "Walk-forward", x: 6, y: 8, w: 6, h: 8, component: WalkForward },
  { id: "training", title: "Training Monitor", x: 0, y: 16, w: 4, h: 8, component: TrainingMonitor },
  { id: "quality", title: "Prediction Quality", x: 4, y: 16, w: 4, h: 8, component: PredictionQuality },
  { id: "backtest", title: "Backtest Replay", x: 8, y: 16, w: 4, h: 8, component: BacktestReplay },
  { id: "mc", title: "Monte Carlo Theater", x: 0, y: 24, w: 6, h: 8, component: MonteCarlo },
  { id: "inference", title: "Inference & Sensitivity", x: 6, y: 24, w: 6, h: 8, component: Significance },
  { id: "race", title: "Model Race", x: 0, y: 32, w: 6, h: 8, component: ModelRace },
  { id: "market", title: "Live Market", x: 6, y: 32, w: 6, h: 8, component: MarketMode },
] as const;

const defaultLayout: Layout = panelSpec.map(({ id, x, y, w, h }) => ({ i: id, x, y, w, h, minW: 3, minH: 6 }));
const layoutsKey = "srp-live-layout-v1";

function App() {
  const runs = useLabStore((s) => s.runs); const runId = useLabStore((s) => s.runId);
  const theme = useLabStore((s) => s.theme); const connected = useLabStore((s) => s.connected);
  const replaying = useLabStore((s) => s.replaying); const timeRange = useLabStore((s) => s.timeRange);
  const setRuns = useLabStore((s) => s.setRuns); const setRunId = useLabStore((s) => s.setRunId);
  const [layout, setLayout] = useState<Layout>(() => {
    try { return JSON.parse(localStorage.getItem(layoutsKey) ?? "null") as Layout ?? defaultLayout; } catch { return defaultLayout; }
  });
  const layoutRef = useRef(layout);
  const [helpNote, setHelpNote] = useState<{ title: string; text: string } | null>(null);
  const [notice, setNotice] = useState(""); const [busy, setBusy] = useState(false);
  const [compareId, setCompareId] = useState(""); const [compareData, setCompareData] = useState<Record<string, any> | null>(null);
  const [replaySpeed, setReplaySpeed] = useState(4); const replayTimer = useRef<number | null>(null);
  const layoutInput = useRef<HTMLInputElement>(null);
  const { width, containerRef, mounted } = useContainerWidth({ initialWidth: 1200 });
  const activeRun = runs.find((run) => run.run_id === runId);
  const panelHelp = useCallback(async (title: string) => {
    const slug = title === "Data Explorer" ? "02_data_layer" : title === "Feature Lab" ? "03_features" : title === "Walk-forward" ? "06_walk_forward_validation" : title === "Monte Carlo Theater" ? "09_monte_carlo" : title === "Inference & Sensitivity" ? "10_significance" : title === "Backtest Replay" ? "07_signals_and_backtesting" : title === "Model Race" ? "05_models" : "13_visualization";
    try {
      const text = await fetch(`/api/learn/${slug}`).then((r) => r.ok ? r.text() : Promise.reject(new Error("Learning note unavailable")));
      setHelpNote({ title, text });
    } catch { setHelpNote({ title, text: "Learning note unavailable. See docs/learn in the project repository." }); }
  }, []);
  const onLayoutChange = useCallback((next: Layout) => {
    if (JSON.stringify(next) === JSON.stringify(layoutRef.current)) return;
    layoutRef.current = next; setLayout(next); localStorage.setItem(layoutsKey, JSON.stringify(next));
  }, []);

  const refreshRuns = useCallback(async () => {
    try {
      const found = await api<RunSummary[]>("/api/runs"); setRuns(found);
      if (!useLabStore.getState().runId && found.length) {
        setRunId(found.find((run) => run.status === "finished")?.run_id ?? found[0].run_id);
      }
    } catch (error) { setNotice(error instanceof Error ? error.message : String(error)); }
  }, [setRuns, setRunId]);

  useEffect(() => { void refreshRuns(); const timer = window.setInterval(() => void refreshRuns(), 10_000); return () => window.clearInterval(timer); }, [refreshRuns]);
  useEffect(() => { document.documentElement.classList.toggle("light-theme", theme === "light"); }, [theme]);
  useEffect(() => () => { if (replayTimer.current != null) window.clearInterval(replayTimer.current); }, [runId]);

  useEffect(() => {
    let alive = true;
    if (!runId || !compareId) { setCompareData(null); return; }
    void Promise.all([getArtifactText(runId, "summary.json"), getArtifactText(compareId, "summary.json")])
      .then(([left, right]) => { if (alive) setCompareData({ left: JSON.parse(left), right: JSON.parse(right) }); })
      .catch((error: unknown) => { if (alive) setNotice(error instanceof Error ? error.message : String(error)); });
    return () => { alive = false; };
  }, [runId, compareId]);

  useEffect(() => {
    if (!runId || replaying) { useLabStore.getState().setConnected(false); return; }
    let disposed = false; let socket: WebSocket | null = null; let fallback: EventSource | null = null; let retryTimer = 0;
    const pending: PipelineEvent[] = [];
    let overflowed = false;
    const setState = useLabStore.getState().setSnapshot;
    const fetchSnapshot = () => void api<RunStateSnapshot>(`/api/runs/${encodeURIComponent(runId)}/state`).then((state) => { if (!disposed) setState(state); }).catch(() => undefined);
    const enqueue = (event: PipelineEvent) => {
      if (pending.length >= 20_000) { overflowed = true; socket?.close(); return; }
      pending.push(event);
    };
    const flush = () => {
      if (!pending.length) return;
      const batch = pending.splice(0);
      let state = useLabStore.getState().state;
      for (const event of batch) if (state && event.sequence != null && event.sequence > (state.sequence ?? 0)) state = reduceEventSnapshot(state, event);
      useLabStore.getState().applyEvents(batch);
      if (state) setState(state);
      if (overflowed) { overflowed = false; fetchSnapshot(); }
    };
    const flushTimer = window.setInterval(flush, 50);
    fetchSnapshot();
    const connect = () => {
      if (disposed) return;
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(`${protocol}//${window.location.host}/ws/events?run_id=${encodeURIComponent(runId)}`);
      socket.onopen = () => { useLabStore.getState().setConnected(true); fallback?.close(); fallback = null; };
      socket.onmessage = (message) => {
        try {
          const frame = JSON.parse(String(message.data)) as { kind: string; state?: RunStateSnapshot; event?: PipelineEvent };
          if (frame.kind === "snapshot" && frame.state) setState(frame.state);
          if (frame.kind === "event" && frame.event) enqueue(frame.event);
        } catch { /* An invalid frame is ignored; the JSONL event log remains authoritative. */ }
      };
      socket.onclose = () => {
        if (disposed) return;
        useLabStore.getState().setConnected(false);
        if (!fallback) {
          fallback = new EventSource(`/sse/events?run_id=${encodeURIComponent(runId)}`);
          fallback.onopen = () => useLabStore.getState().setConnected(true);
          fallback.addEventListener("snapshot", (event) => { try { setState(JSON.parse((event as MessageEvent).data) as RunStateSnapshot); } catch { /* skip malformed snapshot */ } });
          const names = ["run_started", "run_finished", "run_failed", "stage_started", "stage_progress", "stage_finished", "log_line", "resource_sample", "ticker_downloaded", "validation_issue", "feature_batch_computed", "fold_started", "tree_progress", "epoch_end", "fold_finished", "prediction_batch", "backtest_step", "metrics_update", "mc_progress", "mc_path_batch", "null_sample", "sensitivity_cell", "live_tick", "live_prediction", "live_outcome"];
          for (const name of names) fallback.addEventListener(name, (event) => { try { enqueue(JSON.parse((event as MessageEvent).data) as PipelineEvent); } catch { /* skip malformed event */ } });
          fallback.onerror = () => { useLabStore.getState().setConnected(false); };
        }
        retryTimer = window.setTimeout(connect, 2_000);
      };
      socket.onerror = () => socket?.close();
    };
    connect();
    const stateTimer = window.setInterval(fetchSnapshot, 30_000);
    return () => { flush(); disposed = true; window.clearTimeout(retryTimer); window.clearInterval(stateTimer); window.clearInterval(flushTimer); socket?.close(); fallback?.close(); useLabStore.getState().setConnected(false); };
  }, [runId, replaying]);

  useEffect(() => {
    const keyboard = (event: KeyboardEvent) => {
      if (event.key === "Escape") setHelpNote(null);
      if (event.key === "?" && !event.ctrlKey && !event.metaKey) void panelHelp("Live Lab");
      if (event.key.toLowerCase() === "r" && !event.ctrlKey && !event.metaKey && runId) void replaySavedEvents();
    };
    window.addEventListener("keydown", keyboard);
    return () => window.removeEventListener("keydown", keyboard);
  });

  async function runDefault() {
    setBusy(true); setNotice("");
    try { const result = await api<{ run_id: string }>("/api/runs/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) }); setRunId(result.run_id); await refreshRuns(); setNotice(`Started run ${result.run_id}`); }
    catch (error) { setNotice(error instanceof Error ? error.message : String(error)); }
    finally { setBusy(false); }
  }
  async function replaySavedEvents() {
    if (!runId) return;
    if (replaying) {
      if (replayTimer.current != null) window.clearInterval(replayTimer.current);
      replayTimer.current = null; useLabStore.getState().setReplaying(false); setNotice("Exited event replay."); return;
    }
    setBusy(true); setNotice("Loading recorded event stream…");
    try {
      const all: PipelineEvent[] = []; let after = 0;
      while (true) {
        const page = await api<PipelineEvent[]>(`/api/runs/${encodeURIComponent(runId)}/events?after_sequence=${after}&limit=10000`);
        if (!page.length) break;
        all.push(...page); after = page.at(-1)?.sequence ?? after;
        if (page.length < 10_000) break;
      }
      if (!all.length) { setNotice("This run has no recorded events to replay."); return; }
      const chosenRun = runId; useLabStore.getState().setReplaying(true);
      useLabStore.getState().setSnapshot({ run_id: chosenRun, status: "pending", stage: "replay", sequence: 0, stage_status: {}, folds: {}, resources: [], logs: [] });
      useLabStore.setState({ events: [] });
      setNotice(`Replaying ${all.length.toLocaleString()} recorded events at ${replaySpeed}×.`);
      const startClock = performance.now(); const startTimestamp = Date.parse(all[0].timestamp);
      let index = 0;
      replayTimer.current = window.setInterval(() => {
        const elapsed = performance.now() - startClock; const batch: PipelineEvent[] = [];
        while (index < all.length && (Date.parse(all[index].timestamp) - startTimestamp) / replaySpeed <= elapsed) batch.push(all[index++]);
        if (batch.length) {
          useLabStore.getState().applyEvents(batch);
          let state = useLabStore.getState().state;
          if (state) { for (const item of batch) state = reduceEventSnapshot(state, item); useLabStore.getState().setSnapshot(state); }
        }
        if (index >= all.length) { if (replayTimer.current != null) window.clearInterval(replayTimer.current); replayTimer.current = null; setNotice(`Replay complete · ${all.length.toLocaleString()} events.`); }
      }, 50);
    } catch (error) { setNotice(error instanceof Error ? error.message : String(error)); }
    finally { setBusy(false); }
  }
  function exportLayout() {
    const file = new Blob([JSON.stringify(layout, null, 2)], { type: "application/json" }); const url = URL.createObjectURL(file); const anchor = document.createElement("a"); anchor.href = url; anchor.download = "srp-live-layout.json"; anchor.click(); URL.revokeObjectURL(url);
  }
  async function importLayout(file?: File) {
    if (!file) return;
    try {
      const parsed: unknown = JSON.parse(await file.text());
      if (!Array.isArray(parsed)) throw new Error("Layout file must contain a grid layout array.");
      const allowed = new Set<string>(panelSpec.map((panel) => panel.id));
      const next = parsed.filter((item): item is { i: string; x: number; y: number; w: number; h: number } =>
        typeof item === "object" && item !== null && "i" in item && allowed.has(String(item.i)) && ["x", "y", "w", "h"].every((key) => typeof (item as Record<string, unknown>)[key] === "number"),
      );
      if (!next.length) throw new Error("Layout file contains no valid Live Lab panels.");
      layoutRef.current = next; setLayout(next); localStorage.setItem(layoutsKey, JSON.stringify(next)); setNotice(`Imported ${next.length} panel positions.`);
    } catch (error) { setNotice(error instanceof Error ? error.message : String(error)); }
    if (layoutInput.current) layoutInput.current.value = "";
  }
  const cols = width < 720 ? 1 : 12;
  const visibleLayout = useMemo(() => cols === 1 ? layout.map((item, i) => ({ ...item, x: 0, y: i * 8, w: 1, h: Math.max(6, item.h) })) : layout, [cols, layout]);
  return <main className="app-shell">
    <header className="app-header">
      <div className="brand"><div className="brand-mark"><Activity size={19}/></div><div><strong>SRP <span>LIVE LAB</span></strong><small>Research telemetry · observer only</small></div></div>
      <div className="header-controls">
        <span className={`connection ${connected ? "connected" : "disconnected"}`}><i/> {connected ? "STREAM CONNECTED" : "EVENT STREAM DISCONNECTED"}</span>
        <select aria-label="Choose run" value={runId} onChange={(e) => setRunId(e.target.value)}><option value="">Select run…</option>{runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id} · {run.status} · {run.model ?? "unknown"}</option>)}</select>
        <select aria-label="Compare saved run" value={compareId} onChange={(e) => setCompareId(e.target.value)}><option value="">Compare runs…</option>{runs.filter((run) => run.run_id !== runId).map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id} · {run.model ?? "unknown"}</option>)}</select>
        <select aria-label="Time range" value={timeRange} onChange={(e) => useLabStore.getState().setTimeRange(e.target.value)}>{timeRange.startsWith("dates:") && <option value={timeRange}>Linked date range</option>}<option value="all">All</option><option value="12m">12 months</option><option value="3m">3 months</option><option value="1m">1 month</option></select>
        <select aria-label="Replay speed" value={replaySpeed} onChange={(e) => setReplaySpeed(Number(e.target.value))}><option value={1}>1× replay</option><option value={4}>4× replay</option><option value={16}>16× replay</option></select>
        <button className="layout-tool" onClick={() => void replaySavedEvents()} disabled={busy || !runId}><RotateCcw size={13}/>{replaying ? "Exit replay" : "Replay events"}</button>
        <button className="primary-button" onClick={() => void runDefault()} disabled={busy}><Play size={15}/>{busy ? "Starting…" : "Run experiment"}</button>
        <button className="icon-button" title="Refresh runs" onClick={() => void refreshRuns()}><RefreshCw size={15}/></button>
        <button className="icon-button" title="Export layout" onClick={exportLayout}><Download size={15}/></button>
        <button className="layout-tool" onClick={() => layoutInput.current?.click()}>Import layout</button><input ref={layoutInput} type="file" accept="application/json,.json" aria-label="Import dashboard layout" hidden onChange={(e) => void importLayout(e.target.files?.[0])}/>
        <button className="icon-button" title="Toggle theme" onClick={() => useLabStore.getState().toggleTheme()}>{theme === "dark" ? <Sun size={16}/> : <Moon size={16}/>}</button>
      </div>
    </header>
    <div className="subheader"><div><b>{activeRun?.run_id ?? "No run selected"}</b><span>{activeRun?.tickers.join(" · ") ?? "Start an experiment or choose a saved run"}</span></div><div className="sub-actions"><span>{replaying ? "event replay" : activeRun?.status ?? "ready"}</span><button className="layout-tool" onClick={() => { layoutRef.current = defaultLayout; setLayout(defaultLayout); localStorage.removeItem(layoutsKey); }}>Reset layout</button><button className="layout-tool" onClick={() => setNotice("Layout changes save automatically in this browser.")}><BookOpen size={13}/> Layout saved locally</button></div></div>
    {compareData && <div className="compare-strip"><b>Run comparison</b><span>{compareData.left.model} ({compareData.left.run_id}) vs {compareData.right.model} ({compareData.right.run_id})</span><span>Net Sharpe: {formatMetric(compareData.left.portfolio_metrics?.sharpe)} vs {formatMetric(compareData.right.portfolio_metrics?.sharpe)}</span><span>CAGR: {formatPercent(compareData.left.portfolio_metrics?.cagr)} vs {formatPercent(compareData.right.portfolio_metrics?.cagr)}</span><span>Max drawdown: {formatPercent(compareData.left.portfolio_metrics?.max_drawdown)} vs {formatPercent(compareData.right.portfolio_metrics?.max_drawdown)}</span><span>Periods: {compareData.left.first_date}–{compareData.left.last_date} vs {compareData.right.first_date}–{compareData.right.last_date}</span></div>}
    {notice && <div className="notice" role="status">{notice}<button onClick={() => setNotice("")}>Dismiss</button></div>}
    {!runId && <div className="welcome"><div className="eyebrow">11 linked research panels</div><h1>Observe the whole research run.</h1><p>Start a configured experiment or choose a saved run. Charts load only recorded run data; the dashboard does not create synthetic market or strategy output.</p><button className="primary-button" onClick={() => void runDefault()} disabled={busy}><Play size={15}/>{busy ? "Starting…" : "Start configured experiment"}</button></div>}
    <section ref={containerRef} className="grid-shell" aria-label="Live Lab panels">
      {mounted && <GridLayout width={width} layout={visibleLayout} gridConfig={{ cols, rowHeight: 36, margin: [12, 12], containerPadding: [0, 0], maxRows: Infinity }} dragConfig={{ enabled: true, bounded: true, handle: ".drag-handle", cancel: ".nodrag", threshold: 4, allowMobileScroll: true }} resizeConfig={{ enabled: true, handles: ["se"] }} compactor={verticalCompactor} onLayoutChange={(next) => { if (cols > 1) onLayoutChange(next); }}>
        {panelSpec.map(({ id, title, component: Component }) => <div key={id} className="grid-item"><Suspense fallback={<div className="panel-card empty-chart">Loading {title} panel…</div>}><Component help={() => void panelHelp(title)}/></Suspense></div>)}
      </GridLayout>}
    </section>
    {helpNote && <div className="modal-backdrop" role="presentation" onClick={() => setHelpNote(null)}><section className="help-modal" role="dialog" aria-modal="true" aria-label={`Learning note: ${helpNote.title}`} onClick={(e) => e.stopPropagation()}><header><div><span className="eyebrow">LEARNING NOTE</span><h2>{helpNote.title}</h2></div><button className="icon-button" onClick={() => setHelpNote(null)}>×</button></header><pre>{helpNote.text}</pre></section></div>}
    <footer>Loopback dashboard · read-only analysis · run outputs are immutable · <kbd>?</kbd> panel help</footer>
  </main>;
}

function reduceEventSnapshot(current: RunStateSnapshot, event: PipelineEvent): RunStateSnapshot {
  if (current.run_id !== event.run_id) return current;
  const payload = event.payload as Record<string, unknown>;
  const next: RunStateSnapshot = { ...current, sequence: event.sequence ?? current.sequence, stage: event.stage };
  if (event.type === "run_started") next.status = "running";
  if (event.type === "run_finished") { next.status = String(payload.status ?? "finished"); next.finished_at = event.timestamp; }
  if (event.type === "run_failed") { next.status = "failed"; next.error = payload; }
  if (["stage_started", "stage_progress", "stage_finished"].includes(event.type)) {
    const name = event.stage; next.stage_status = { ...(current.stage_status ?? {}), [name]: { ...(current.stage_status?.[name] ?? {}), ...payload, status: event.type === "stage_finished" ? "finished" : event.type === "stage_started" ? "running" : current.stage_status?.[name]?.status } };
  }
  if (event.type === "resource_sample") next.resources = [...(current.resources ?? []).slice(-119), payload];
  if (event.type === "log_line") next.logs = [...(current.logs ?? []).slice(-499), payload];
  if (event.type === "fold_started" || event.type === "fold_finished") { const key = `${String(payload.ticker ?? "")}:${String(payload.fold ?? "")}`; next.folds = { ...(current.folds ?? {}), [key]: { ...(current.folds?.[key] ?? {}), ...payload, status: event.type === "fold_finished" ? "finished" : "running" } }; }
  if (event.type === "metrics_update") next.latest_metrics = payload;
  return next;
}

function formatMetric(value: unknown): string { return typeof value === "number" ? value.toFixed(2) : "—"; }
function formatPercent(value: unknown): string { return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—"; }

export default App;
