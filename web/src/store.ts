import { create } from "zustand";
import type { RunSummary } from "./api";
import type { PipelineEvent } from "./types/events";
import type { RunStateSnapshot } from "./types/state";

type LabStore = {
  runs: RunSummary[];
  runId: string;
  state: RunStateSnapshot | null;
  events: PipelineEvent[];
  connected: boolean;
  replaying: boolean;
  ticker: string;
  selectedFold: number | null;
  timeRange: string;
  theme: "dark" | "light";
  setRuns: (runs: RunSummary[]) => void;
  setRunId: (runId: string) => void;
  setSnapshot: (state: RunStateSnapshot) => void;
  applyEvent: (event: PipelineEvent) => void;
  applyEvents: (events: PipelineEvent[]) => void;
  setConnected: (connected: boolean) => void;
  setReplaying: (replaying: boolean) => void;
  setTicker: (ticker: string) => void;
  setFold: (fold: number | null) => void;
  setTimeRange: (range: string) => void;
  toggleTheme: () => void;
};

const initialTheme = typeof localStorage !== "undefined" && localStorage.getItem("srp-theme") === "light" ? "light" : "dark";

export const useLabStore = create<LabStore>((set) => ({
  runs: [], runId: "", state: null, events: [], connected: false, replaying: false, ticker: "", selectedFold: null,
  timeRange: "all", theme: initialTheme,
  setRuns: (runs) => set({ runs }),
  setRunId: (runId) => set({ runId, state: null, events: [], selectedFold: null, replaying: false }),
  setSnapshot: (state) => set({ state }),
  applyEvent: (event) => set((current) => ({ events: [...current.events.slice(-999), event] })),
  applyEvents: (events) => set((current) => ({ events: [...current.events, ...events].slice(-1_000) })),
  setConnected: (connected) => set({ connected }),
  setReplaying: (replaying) => set({ replaying, connected: false }),
  setTicker: (ticker) => set({ ticker }),
  setFold: (selectedFold) => set({ selectedFold }),
  setTimeRange: (timeRange) => set({ timeRange }),
  toggleTheme: () => set((current) => {
    const theme = current.theme === "dark" ? "light" : "dark";
    localStorage.setItem("srp-theme", theme);
    return { theme };
  }),
}));

