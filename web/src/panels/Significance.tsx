import { useEffect, useState } from "react";
import { getArtifactText } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { MiniStat } from "../components/MiniStat";
import { Plot } from "../components/Plot";
import { useRunData } from "../components/useRunData";
import { useLabStore } from "../store";

export default function Significance({ help }: { help: () => void }) {
  const runId = useLabStore((s) => s.runId); const [result, setResult] = useState<Record<string, unknown> | null>(null); const [error, setError] = useState("");
  const { data: sensitivity } = useRunData<{ rows: Record<string, unknown>[] }>("sensitivity");
  useEffect(() => {
    let alive = true;
    setResult(null); setError("");
    if (!runId) return () => { alive = false; };
    void getArtifactText(runId, "monte_carlo/significance.json")
      .then((text) => { if (alive) setResult(JSON.parse(text) as Record<string, unknown>); })
      .catch((e: unknown) => { if (alive) setError(String(e)); });
    return () => { alive = false; };
  }, [runId]);
  const cells = sensitivity?.rows ?? [];
  const frequencies = [...new Set(cells.map((cell) => Number(cell.refit_frequency)))].filter(Number.isFinite);
  const frequency = frequencies[0];
  const selected = cells.filter((cell) => Number(cell.refit_frequency) === frequency);
  const costs = [...new Set(selected.map((cell) => Number(cell.total_cost_bps)))].sort((a, b) => a - b);
  const thresholds = [...new Set(selected.map((cell) => Number(cell.threshold)))].sort((a, b) => a - b);
  const heat = [{ x: costs, y: thresholds, z: thresholds.map((threshold) => costs.map((cost) => { const cell = selected.find((item) => Number(item.threshold) === threshold && Number(item.total_cost_bps) === cost); return typeof cell?.sharpe === "number" ? cell.sharpe : null; })), type: "heatmap", colorscale: "RdYlGn", colorbar: { title: { text: "Sharpe" } } }];
  return <Panel title="Inference & Sensitivity" tag="PSR · DSR · MTRL" onHelp={help}><LoadingState loading={false} error={error}><div className="stats-grid three"><MiniStat label="PSR" value={typeof result?.probabilistic_sharpe_ratio === "number" ? Number(result.probabilistic_sharpe_ratio).toFixed(3) : "—"}/><MiniStat label="DSR" value={typeof result?.deflated_sharpe_ratio === "number" ? Number(result.deflated_sharpe_ratio).toFixed(3) : "—"}/><MiniStat label="Strategies tried" value={typeof result?.trials === "number" ? result.trials : "—"}/></div><div className="significance-box"><div><b>Minimum track record</b><span>{result?.minimum_track_record_length == null ? "Not available" : Number(result.minimum_track_record_length).toFixed(0) + " observations"}</span></div><div><b>Interpretation</b><p>PSR adjusts for sample length and return distribution. DSR additionally penalizes strategy selection across tried configurations. MTRL estimates the evidence horizon for a Sharpe threshold.</p></div>{result?.reason != null && <div className="muted">{String(result.reason)}</div>}</div>{selected.length ? <><p className="muted">Sensitivity surface at refit cadence {frequency} sessions · axes show transaction cost and signal threshold.</p><Plot data={heat} title="Sharpe sensitivity · cost × threshold" height={200}/></> : <p className="muted">Sensitivity surface is not in this run.</p>}</LoadingState></Panel>;
}
