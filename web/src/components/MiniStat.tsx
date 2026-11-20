export function MiniStat({ label, value, suffix = "" }: { label: string; value: string | number | null | undefined; suffix?: string }) {
  return <div className="stat-card"><div className="stat-label">{label}</div><div className="stat-value">{value ?? "—"}{value != null && suffix}</div></div>;
}
