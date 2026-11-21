import { useEffect, useMemo, useRef, useState } from "react";
import type { Config, Data, Layout } from "plotly.js-dist-min";

export type TraceInput = Record<string, unknown>;
type PlotlyApi = {
  newPlot: (target: HTMLElement, traces: Data[], layout: Partial<Layout>, config: Partial<Config>) => Promise<unknown>;
  react: (target: HTMLElement, traces: Data[], layout: Partial<Layout>, config: Partial<Config>) => Promise<unknown>;
  purge: (target: HTMLElement) => void;
};

function bundleFor(traces: TraceInput[]): "finance" | "gl2d" | "cartesian" {
  if (traces.some((trace) => trace.type === "candlestick" || trace.type === "ohlc")) return "finance";
  if (traces.some((trace) => trace.type === "scattergl")) return "gl2d";
  return "cartesian";
}

async function loadBundle(kind: "finance" | "gl2d" | "cartesian"): Promise<PlotlyApi> {
  const module = kind === "finance"
    ? await import("plotly.js-finance-dist-min")
    : kind === "gl2d"
      ? await import("plotly.js-gl2d-dist-min")
      : await import("plotly.js-cartesian-dist-min");
  return module.default as unknown as PlotlyApi;
}

export function Plot({ data, title, height = 230, kind }: { data: TraceInput[]; title?: string; height?: number; kind?: string }) {
  const ref = useRef<HTMLDivElement>(null); const plotlyRef = useRef<PlotlyApi | null>(null);
  const [visible, setVisible] = useState(false);
  const traceBundle = bundleFor(data);
  const layout = useMemo<Partial<Layout>>(() => ({
    title: title ? { text: title, font: { size: 12 } } : undefined,
    height, autosize: true, margin: { l: 48, r: 16, t: title ? 36 : 12, b: 36 },
    paper_bgcolor: "transparent", plot_bgcolor: "transparent", font: { color: "#91a4ba", size: 10 },
    xaxis: { gridcolor: "#25374d", zerolinecolor: "#25374d" },
    yaxis: { gridcolor: "#25374d", zerolinecolor: "#25374d" },
    showlegend: data.length > 1, legend: { orientation: "h", y: 1.15 },
  }), [title, height, data.length]);
  const config = useMemo<Partial<Config>>(() => ({ responsive: true, displaylogo: false, displayModeBar: "hover", scrollZoom: true, toImageButtonOptions: { format: "png", scale: 2 } }), []);

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) setVisible(true);
    }, { rootMargin: "250px" });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const element = ref.current;
    if (!visible || !element || !data.length) return;
    let cancelled = false;
    void loadBundle(traceBundle).then(async (plotly) => {
      if (cancelled || !ref.current) return;
      plotlyRef.current = plotly;
      await plotly.newPlot(element, data as Data[], layout, config);
    });
    return () => { cancelled = true; if (plotlyRef.current && element) plotlyRef.current.purge(element); plotlyRef.current = null; };
  }, [visible, traceBundle]);

  useEffect(() => {
    const element = ref.current;
    if (plotlyRef.current && element && visible && data.length) void plotlyRef.current.react(element, data as Data[], layout, config);
  }, [data, layout, config, visible]);

  return data.length ? <div className="plot-wrap" ref={ref} style={{ height }} aria-label={title ?? "interactive chart"} data-chart-kind={kind ?? traceBundle} /> : <div className="empty-chart">No chart data in this run yet.</div>;
}
