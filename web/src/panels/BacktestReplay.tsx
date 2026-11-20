import { useMemo, useRef, useState } from "react";
import { Play, Pause } from "lucide-react";
import { type ApiRows, dateAt, numberAt, filterRowsByRange } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { FastSeries } from "../components/FastSeries";
import { useRunData } from "../components/useRunData";
import { useLabStore } from "../store";

export default function BacktestReplay({ help }: { help: () => void }) {
  const { data, error, loading } = useRunData<ApiRows>("backtest?points=10000"); const [cursor, setCursor] = useState(1); const [playing, setPlaying] = useState(false);
  const playbackTimer = useRef<number | null>(null);
  const timeRange = useLabStore((s) => s.timeRange);
  const rows = filterRowsByRange(data?.rows ?? [], timeRange); const shown = rows.slice(0, Math.max(2, Math.floor(rows.length * cursor)));
  const x = useMemo(() => shown.map((row) => Date.parse(dateAt(row)) / 1000), [shown]);
  const lines = useMemo(() => [{ label: "Net equity", color: "#42d392", values: shown.map((row) => numberAt(row, "equity_curve", "equity")) }, { label: "Benchmark", color: "#91a4ba", values: shown.map((row) => numberAt(row, "benchmark_equity")) }], [shown]);
  function togglePlayback() {
    if (playing) { if (playbackTimer.current != null) window.clearInterval(playbackTimer.current); playbackTimer.current = null; setPlaying(false); return; }
    if (cursor >= 1) setCursor(0.02);
    setPlaying(true);
    playbackTimer.current = window.setInterval(() => setCursor((value) => {
      if (value >= 1) { if (playbackTimer.current != null) window.clearInterval(playbackTimer.current); playbackTimer.current = null; setPlaying(false); return 1; }
      return Math.min(1, value + 0.01);
    }), 80);
  }
  return <Panel title="Backtest Replay" tag="net of costs" onHelp={help}><LoadingState loading={loading} error={error}><FastSeries x={x} lines={lines} height={220} onSelect={(start, end) => useLabStore.getState().setTimeRange(`dates:${new Date(start * 1000).toISOString().slice(0, 10)}:${new Date(end * 1000).toISOString().slice(0, 10)}`)}/><div className="replay-controls"><button className="small-button" onClick={togglePlayback}>{playing ? <Pause size={14}/> : <Play size={14}/>} {playing ? "Pause" : "Replay"}</button><input aria-label="Replay position" type="range" min="0.02" max="1" step="0.01" value={cursor} onChange={(e) => setCursor(Number(e.target.value))}/><span>{shown.length}/{rows.length} sessions</span></div></LoadingState></Panel>;
}
