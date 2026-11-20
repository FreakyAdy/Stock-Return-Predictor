export type RunSummary = {
  run_id: string;
  directory: string;
  created_at?: string;
  status: string;
  model?: string;
  tickers: string[];
};

export type ApiRows = { rows: Record<string, unknown>[]; [key: string]: unknown };

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${detail.slice(0, 240)}`);
  }
  return (await response.json()) as T;
}

export async function getArtifactText(runId: string, name: string): Promise<string> {
  const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/artifacts/${name}`);
  if (!response.ok) throw new Error(`Artifact ${name} is not available yet.`);
  return response.text();
}

export function parseCsv(text: string): Record<string, string>[] {
  const [headerLine, ...lines] = text.trim().split(/\r?\n/);
  if (!headerLine) return [];
  const headers = headerLine.split(",").map((part) => part.replace(/^"|"$/g, ""));
  return lines.map((line) => {
    const cells = line.split(",");
    return Object.fromEntries(headers.map((key, index) => [key, (cells[index] ?? "").replace(/^"|"$/g, "")]));
  });
}

export function numberAt(row: Record<string, unknown>, ...keys: string[]): number | null {
  for (const key of keys) {
    const value = row[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim() && Number.isFinite(Number(value))) return Number(value);
  }
  return null;
}

export function dateAt(row: Record<string, unknown>): string {
  const value = row.date ?? row.timestamp ?? row.test_start ?? row.test_end ?? "";
  return String(value).slice(0, 10);
}

export function filterRowsByRange(rows: Record<string, unknown>[], range: string): Record<string, unknown>[] {
  if (range.startsWith("dates:")) {
    const [, start, end] = range.split(":");
    const low = Date.parse(start ?? ""); const high = Date.parse(end ?? "");
    if (Number.isFinite(low) && Number.isFinite(high)) {
      return rows.filter((row) => { const date = Date.parse(dateAt(row)); return date >= low && date <= high; });
    }
  }
  const months = range === "1m" ? 1 : range === "3m" ? 3 : range === "12m" ? 12 : 0;
  if (!months || !rows.length) return rows;
  const latest = Date.parse(dateAt(rows.at(-1) ?? {}));
  if (!Number.isFinite(latest)) return rows;
  const cutoff = new Date(latest);
  cutoff.setMonth(cutoff.getMonth() - months);
  return rows.filter((row) => Date.parse(dateAt(row)) >= cutoff.getTime());
}
