import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { useEffect, useMemo, useRef } from "react";
import { largestTriangleThreeBuckets } from "./lttb";

export type FastLine = { label: string; color: string; values: (number | null)[] };

export function FastSeries({ x, lines, height = 220, onSelect }: { x: number[]; lines: FastLine[]; height?: number; onSelect?: (start: number, end: number) => void }) {
  const container = useRef<HTMLDivElement>(null); const chart = useRef<uPlot | null>(null);
  const packed = useMemo(() => {
    const indices = largestTriangleThreeBuckets({ x, y: lines[0]?.values ?? [] }, 2_000);
    const picked = new Set(indices.x.map((value, index) => {
      let found = x.indexOf(value, index ? x.indexOf(indices.x[index - 1]) + 1 : 0);
      if (found < 0) found = x.indexOf(value);
      return found;
    }));
    const selected = [...picked].filter((value) => value >= 0).sort((a, b) => a - b);
    return [selected.map((index) => x[index]), ...lines.map((line) => selected.map((index) => line.values[index] ?? null))] as uPlot.AlignedData;
  }, [x, lines]);
  useEffect(() => {
    const element = container.current;
    if (!element) return;
    const width = Math.max(250, element.clientWidth);
    const options: uPlot.Options = {
      width, height, cursor: { drag: { setScale: true } }, select: { show: true, left: 0, top: 0, width: 0, height: 0 },
      scales: { x: { time: true } },
      axes: [{ stroke: "#91a4ba", grid: { stroke: "#25374d", width: 1 }, ticks: { stroke: "#25374d" } }, { stroke: "#91a4ba", grid: { stroke: "#25374d", width: 1 }, ticks: { stroke: "#25374d" } }],
      series: [{}, ...lines.map((line) => ({ label: line.label, stroke: line.color, width: 1.5 }))],
      hooks: { setSelect: [(plot) => { const min = plot.posToVal(plot.select.left, "x"); const max = plot.posToVal(plot.select.left + plot.select.width, "x"); if (onSelect && Number.isFinite(min) && Number.isFinite(max) && plot.select.width > 3) onSelect(min, max); }] },
    };
    chart.current = new uPlot(options, packed, element);
    const observer = new ResizeObserver((entries) => { const width = entries[0]?.contentRect.width; if (width && chart.current) chart.current.setSize({ width, height }); });
    observer.observe(element);
    return () => { observer.disconnect(); chart.current?.destroy(); chart.current = null; };
  }, [packed, lines, height, onSelect]);
  return <div className="fast-series" ref={container} aria-label="High-density interactive time-series chart"/>;
}


