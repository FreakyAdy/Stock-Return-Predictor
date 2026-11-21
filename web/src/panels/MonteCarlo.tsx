import { useMemo } from "react";
import { type ApiRows, numberAt, dateAt } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { Plot } from "../components/Plot";
import { MiniStat } from "../components/MiniStat";
import { useRunData } from "../components/useRunData";

type BlockLengths = number | { stationary?: number; circular?: number };
type MonteCarloData = ApiRows & { paths?: number; method?: string; block_length?: BlockLengths };

export default function MonteCarlo({ help }: { help: () => void }) {
  const { data, error, loading } = useRunData<MonteCarloData>("monte-carlo?points=1000");
  const rows = data?.rows ?? [];
  const blockLength = typeof data?.block_length === "object" && data.block_length !== null
    ? `S ${data.block_length.stationary ?? "—"} · C ${data.block_length.circular ?? "—"}`
    : data?.block_length ?? "—";
  const chart = useMemo(() => [
    { x: rows.map(dateAt), y: rows.map((r) => numberAt(r, "p05", "q05", "lower_5")), name: "5th percentile", type: "scatter", mode: "lines", line: { color: "#fb7185", width: 1 }, fill: "none" },
    { x: rows.map(dateAt), y: rows.map((r) => numberAt(r, "median", "q50", "p50")), name: "Median wealth", type: "scatter", mode: "lines", line: { color: "#36c7d0", width: 2 } },
    { x: rows.map(dateAt), y: rows.map((r) => numberAt(r, "p95", "q95", "upper_95")), name: "95th percentile", type: "scatter", mode: "lines", line: { color: "#42d392", width: 1 }, fill: "tonexty", fillcolor: "rgba(54,199,208,.08)" },
  ], [rows]);
  return <Panel title="Monte Carlo Theater" tag={rows.length ? "block bootstrap" : "awaiting statistics"} onHelp={help}><LoadingState loading={loading} error={error}><div className="stats-grid three"><MiniStat label="Paths stored" value={data?.paths ?? "—"}/><MiniStat label="Bootstrap type" value={data?.method ?? "—"}/><MiniStat label="Block length" value={blockLength}/></div><Plot data={chart} title="Bootstrap wealth paths · percentile fan" height={225}/><p className="muted">Dependence-preserving resampling replays observed daily return blocks. Confidence bands describe sampling uncertainty, not a forecast.</p></LoadingState></Panel>;
}
