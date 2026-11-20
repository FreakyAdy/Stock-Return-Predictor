import { useMemo } from "react";
import { Panel } from "../components/Panel";
import { Plot } from "../components/Plot";
import { MiniStat } from "../components/MiniStat";
import { useLabStore } from "../store";

export default function TrainingMonitor({ help }: { help: () => void }) {
  const state = useLabStore((s) => s.state); const events = useLabStore((s) => s.events);
  const epochs = state?.epoch_events ?? events.filter((e) => e.type === "epoch_end").map((e) => ({ ...e.payload, type: e.type }));
  const trees = Object.values(state?.tree_progress ?? {});
  const latest = epochs.at(-1) ?? {};
  const trace = useMemo(() => [{ x: epochs.map((e, i) => Number(e.epoch ?? i)), y: epochs.map((e) => Number(e.train_loss ?? NaN)), name: "train loss", type: "scatter", mode: "lines+markers", line: { color: "#a78bfa" } }, { x: epochs.map((e, i) => Number(e.epoch ?? i)), y: epochs.map((e) => Number(e.validation_loss ?? NaN)), name: "validation loss", type: "scatter", mode: "lines+markers", line: { color: "#f1b84b" } }], [epochs]);
  return <Panel title="Training Monitor" tag={epochs.length ? "LSTM epochs" : "tree / fold progress"} onHelp={help}><div className="stats-grid three"><MiniStat label="Epoch" value={typeof latest.epoch === "number" ? latest.epoch : null}/><MiniStat label="Train loss" value={typeof latest.train_loss === "number" ? latest.train_loss.toFixed(5) : null}/><MiniStat label="Validation loss" value={typeof latest.validation_loss === "number" ? latest.validation_loss.toFixed(5) : null}/></div><Plot data={trace} title="Loss by epoch" height={195}/><div className="tree-list">{trees.map((tree, i) => <div key={i}><span>Forest growth</span><b>{String(tree.trees_built ?? 0)}/{String(tree.trees_total ?? 0)} trees</b></div>)}{!epochs.length && !trees.length && <p className="muted">Training details appear as the selected run emits fit events. The fitted estimator and seed are recorded in the manifest.</p>}</div></Panel>;
}
