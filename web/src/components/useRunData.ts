import { useEffect, useState } from "react";
import { api } from "../api";
import { useLabStore } from "../store";

export function useRunData<T>(suffix: string): { data: T | null; error: string; loading: boolean } {
  const runId = useLabStore((state) => state.runId);
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    if (!runId) { setData(null); setError(""); return; }
    let alive = true;
    setLoading(true); setError(""); setData(null);
    api<T>(`/api/runs/${encodeURIComponent(runId)}/${suffix}`)
      .then((value) => { if (alive) setData(value); })
      .catch((reason: unknown) => { if (alive) setError(reason instanceof Error ? reason.message : String(reason)); })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, [runId, suffix]);
  return { data, error, loading };
}
