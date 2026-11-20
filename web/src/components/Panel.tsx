import type { ReactNode } from "react";
import { CircleHelp } from "lucide-react";

export function Panel({ title, tag, children, onHelp }: { title: string; tag?: string; children: ReactNode; onHelp?: () => void }) {
  return <section className="panel-card">
    <header className="panel-header drag-handle"><div className="panel-title">{title}{tag && <span className="panel-tag">{tag}</span>}</div>{onHelp && <button className="icon-button nodrag" title={`Learn about ${title}`} onClick={onHelp}><CircleHelp size={15}/></button>}</header>
    <div className="panel-body">{children}</div>
  </section>;
}

export function LoadingState({ loading, error, children }: { loading: boolean; error: string; children: ReactNode }) {
  if (loading) return <div className="empty-chart"><span className="spinner"/> Loading saved run artifacts…</div>;
  if (error) return <div className="error-card"><strong>Artifact unavailable</strong><br/>{error}</div>;
  return <>{children}</>;
}
