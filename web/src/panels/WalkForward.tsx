import { useMemo } from "react";
import { getArtifactText, parseCsv, numberAt } from "../api";
import { LoadingState, Panel } from "../components/Panel";
import { Plot } from "../components/Plot";
import { useLabStore } from "../store";
import { useEffect, useState } from "react";

const EMPTY_FOLDS: Record<string, Record<string, unknown>> = {};

export default function WalkForward({ help }: { help: () => void }) {
  const runId = useLabStore((s) => s.runId); const [rows, setRows] = useState<Record<string, string>[]>([]); const [error, setError] = useState("");
  useEffect(() => {
    let alive = true;
    setRows([]); setError("");
    if (!runId) return () => { alive = false; };
    void getArtifactText(runId, "fold_metrics.csv")
      .then((text) => { if (alive) setRows(parseCsv(text)); })
      .catch((e: unknown) => { if (alive) setError(String(e)); });
    return () => { alive = false; };
  }, [runId]);
  const folds = useLabStore((s) => s.state?.folds ?? EMPTY_FOLDS);
  const chart = useMemo(() => {
    const points = rows.length
      ? rows.map((row) => ({ date: row.test_start ?? "", ic: numberAt(row, "ic_spearman") }))
      : Object.values(folds).map((fold, index) => ({ date: String(fold.test_start ?? index), ic: numberAt(fold, "ic_spearman") }));
    return points.length ? [{ x: points.map((point) => point.date), y: points.map((point) => point.ic), type: "bar", name: "Fold Spearman IC", marker: { color: "#36c7d0" } }] : [];
  }, [rows, folds]);
  return <Panel title="Walk-forward" tag={`${rows.length || Object.keys(folds).length} folds`} onHelp={help}><LoadingState loading={false} error={error}><Plot data={chart} title="Out-of-sample fold information coefficient" height={235}/><div className="fold-strip">{rows.slice(-16).map((row, i) => <button className="fold-cell" key={i} title={`${row.test_start} · IC ${row.ic_spearman}`} onClick={() => useLabStore.getState().setFold(i + 1)}><span>F{i + 1}</span><i style={{ opacity: Math.max(.25, Math.min(1, Math.abs(numberAt(row, "ic_spearman") ?? 0) * 4)) }}/></button>)}</div></LoadingState></Panel>;
}
