import { Activity, Cpu, MemoryStick, Square } from "lucide-react";
import { useMemo } from "react";
import { api, type RunSummary } from "../api";
import { Panel } from "../components/Panel";
import { MiniStat } from "../components/MiniStat";
import { useLabStore } from "../store";

export default function ControlRoom({ help }: { help: () => void }) {
  const state = useLabStore((s) => s.state);
  const events = useLabStore((s) => s.events);
  const runId = useLabStore((s) => s.runId);
  const resources = state?.resources ?? [];
  const latest = resources.at(-1) ?? {};
  const stages = state?.stage_status ?? {};
  const logs = state?.logs ?? [];
  const active = ["running", "queued"].includes(state?.status ?? "");
  const completion = useMemo(() => {
    const values = Object.values(stages).map(stageProgress);
    return values.length ? Math.round(values.reduce((a, b) => a + b, 0) / values.length) : 0;
  }, [stages]);
  async function start() {
    const result = await api<RunSummary & { run_dir: string }>("/api/runs/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) });
    useLabStore.getState().setRunId(result.run_id);
  }
  async function cancel() {
    if (runId) await api(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
  }
  return <Panel title="Control Room" tag={state?.status ?? "select a run"} onHelp={help}>
    <div className="stats-grid three">
      <MiniStat label="Run progress" value={`${completion}%`} />
      <MiniStat label="Stages" value={`${Object.values(stages).filter((s) => s.status === "finished").length}/${Object.keys(stages).length}`} />
      <MiniStat label="Event sequence" value={state?.sequence ?? events.length} />
    </div>
    <div className="resource-strip">
      <span><Cpu size={14}/> CPU {Number(latest.cpu_percent ?? 0).toFixed(0)}%</span>
      <span><MemoryStick size={14}/> RAM {Number(latest.memory_percent ?? 0).toFixed(0)}% · {Number(latest.memory_used_mb ?? 0).toFixed(0)} MB</span>
      <span><Activity size={14}/> GPU {latest.gpu_percent == null ? "not detected" : `${Number(latest.gpu_percent).toFixed(0)}%`}</span>
      <button className="small-button" onClick={() => void (active ? cancel() : start())}>{active ? <><Square size={13}/> Cancel safely</> : "Run default config"}</button>
    </div>
    <div className="stage-list">{Object.entries(stages).map(([name, stage]) => <div className="stage-row" key={name}>
      <span className={`stage-dot ${String(stage.status)}`}/><span className="stage-name">{name.replaceAll("_", " ")}</span>
      <span className="muted">{stage.elapsed_seconds == null ? String(stage.status) : `${Number(stage.elapsed_seconds).toFixed(1)}s`}</span>
      <div className="progress-track"><i style={{ width: `${stageProgress(stage)}%` }}/></div>
    </div>)}</div>
    <div className="scroll-log">{logs.slice(-8).reverse().map((log, i) => <div key={i}><span className="muted">{String(log.timestamp ?? "").slice(11, 19)}</span> {String(log.message ?? "pipeline event")}</div>)}</div>
  </Panel>;
}

function stageProgress(stage: Record<string, unknown>): number {
  if (stage.status === "finished") return 100;
  const progress = Number(stage.progress ?? 0);
  if (!Number.isFinite(progress)) return 0;
  const percent = progress <= 1 ? progress * 100 : progress;
  return Math.max(0, Math.min(100, percent));
}
