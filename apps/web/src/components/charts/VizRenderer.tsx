"use client";

import { useState, type ReactNode } from "react";
import type { Visualization } from "@/lib/types";
import { isPlainObject } from "@/lib/format";
import { JsonView, btn } from "../ui";
import { BarChart } from "./BarChart";
import { Heatmap } from "./Heatmap";
import { NetworkGraph, type NetEdge, type NetNode } from "./NetworkGraph";
import { toNumbers } from "./scale";
import { XYChart, type RefLine, type XYSeries } from "./XYChart";

const XY_RESERVED = new Set(["type", "title", "x", "y", "x_label", "y_label", "groups", "flagged", "highlight", "labels", "series", "log_x", "log_y", "x_fit", "y_fit", "error", "error_low", "error_high", "kind", "description"]);

function str(v: unknown): string | undefined {
  return typeof v === "string" ? v : undefined;
}

function indexSet(v: unknown): Set<number> | undefined {
  if (!Array.isArray(v) || !v.length) return undefined;
  if (v.every((x) => typeof x === "boolean")) return new Set(v.map((b, i) => (b ? i : -1)).filter((i) => i >= 0));
  if (v.every((x) => typeof x === "number")) return new Set(v as number[]);
  return undefined;
}

function renderXY(spec: Visualization): ReactNode | null {
  const rawX = Array.isArray(spec.x) ? (spec.x as unknown[]) : null;
  let xCategories: string[] | undefined;
  let x = toNumbers(spec.x);
  if (!x && rawX && rawX.every((v) => typeof v === "string")) {
    xCategories = rawX as string[];
    x = rawX.map((_, i) => i);
  }
  const mode: "line" | "points" = spec.type === "scatter" ? "points" : "line";
  const series: XYSeries[] = [];
  const yLabel = str(spec.y_label);
  const y = toNumbers(spec.y);
  const groups = Array.isArray(spec.groups) ? (spec.groups as (string | number)[]) : undefined;
  if (x && y && y.length === x.length) series.push({ name: yLabel ?? "y", x, y, mode, groups: groups?.length === x.length ? groups : undefined });
  if (x && isPlainObject(spec.series)) {
    for (const [name, vals] of Object.entries(spec.series)) {
      const ys = toNumbers(vals);
      if (ys && ys.length === x.length) series.push({ name, x, y: ys, mode });
    }
  } else if (x && Array.isArray(spec.series)) {
    const ys = toNumbers(spec.series);
    if (ys && ys.length === x.length) series.push({ name: "series", x, y: ys, mode: "line" });
  }
  const refLines: RefLine[] = [];
  for (const [k, v] of Object.entries(spec)) {
    if (XY_RESERVED.has(k)) continue;
    if (typeof v === "number" && Number.isFinite(v)) refLines.push({ y: v, label: k.replace(/_/g, " ") });
    const ys = toNumbers(v);
    if (x && ys && ys.length === x.length) series.push({ name: k.replace(/_/g, " "), x, y: ys, mode: "line", dashed: true });
  }
  const xf = toNumbers(spec.x_fit);
  const yf = toNumbers(spec.y_fit);
  if (xf && yf && xf.length === yf.length) series.push({ name: "fit", x: xf, y: yf, mode: "line" });
  if (!series.length) return null;
  return (
    <XYChart
      series={series}
      xLabel={str(spec.x_label)}
      yLabel={yLabel}
      refLines={refLines}
      highlight={indexSet(spec.flagged) ?? indexSet(spec.highlight)}
      highlightLabel={spec.flagged ? "flagged" : "highlighted"}
      logX={spec.log_x === true}
      logY={spec.log_y === true}
      xCategories={xCategories}
      ariaLabel={`${spec.type} chart: ${str(spec.title) ?? "untitled"}`}
    />
  );
}

function renderBar(spec: Visualization): ReactNode | null {
  const y = toNumbers(spec.y);
  if (!y || !Array.isArray(spec.x) || (spec.x as unknown[]).length !== y.length) return null;
  const labels = (spec.x as unknown[]).map((v) => String(v));
  let errorLow = toNumbers(spec.error_low) ?? undefined;
  let errorHigh = toNumbers(spec.error_high) ?? undefined;
  const err = toNumbers(spec.error);
  if (!errorLow && err && err.length === y.length) {
    errorLow = y.map((v, i) => v - err[i]);
    errorHigh = y.map((v, i) => v + err[i]);
  }
  return (
    <BarChart
      labels={labels}
      values={y}
      errorLow={errorLow?.length === y.length ? errorLow : undefined}
      errorHigh={errorHigh?.length === y.length ? errorHigh : undefined}
      xLabel={str(spec.x_label)}
      yLabel={str(spec.y_label)}
      logY={spec.log_y === true}
      ariaLabel={`bar chart: ${str(spec.title) ?? "untitled"}`}
    />
  );
}

function renderHistogram(spec: Visualization): ReactNode | null {
  const values = (toNumbers(spec.values) ?? []).filter(Number.isFinite);
  if (!values.length) return null;
  const marker = typeof spec.marker === "number" ? spec.marker : null;
  const lo = Math.min(...values, marker ?? Infinity);
  const hi = Math.max(...values, marker ?? -Infinity);
  const nb = Math.max(5, Math.min(40, Math.ceil(Math.log2(values.length) + 1)));
  const width = (hi - lo || 1) / nb;
  const edges = Array.from({ length: nb + 1 }, (_, i) => lo + i * width);
  const counts = new Array(nb).fill(0);
  for (const v of values) counts[Math.min(nb - 1, Math.floor((v - lo) / width))]++;
  return (
    <BarChart
      labels={counts.map((_, i) => `${edges[i].toPrecision(3)}–${edges[i + 1].toPrecision(3)}`)}
      values={counts}
      edges={edges}
      marker={marker !== null ? { x: marker, label: `observed ${marker.toPrecision(3)}` } : null}
      xLabel={str(spec.x_label) ?? "value"}
      yLabel="count"
      ariaLabel={`histogram: ${str(spec.title) ?? "untitled"} (${values.length} values, binned in the browser)`}
    />
  );
}

function renderHeatmap(spec: Visualization): ReactNode | null {
  if (!Array.isArray(spec.z)) return null;
  const z = (spec.z as unknown[]).map((row) => (Array.isArray(row) ? row.map((v) => (typeof v === "number" ? v : null)) : []));
  const xl = Array.isArray(spec.x) ? (spec.x as unknown[]).map(String) : z[0]?.map((_, i) => String(i)) ?? [];
  const yl = Array.isArray(spec.y) ? (spec.y as unknown[]).map(String) : z.map((_, i) => String(i));
  return <Heatmap z={z} xLabels={xl} yLabels={yl} ariaLabel={`heatmap: ${str(spec.title) ?? "untitled"}`} />;
}

function renderNetwork(spec: Visualization): ReactNode | null {
  if (!Array.isArray(spec.nodes) || !Array.isArray(spec.edges)) return null;
  const nodes: NetNode[] = (spec.nodes as unknown[]).map((n) => {
    const o = isPlainObject(n) ? n : { id: n };
    return { id: String(o.id), label: str(o.label) ?? String(o.id), color: "#257de0" };
  });
  const edges: NetEdge[] = (spec.edges as unknown[]).filter(isPlainObject).map((e) => {
    const type = str(e.type);
    const sign = typeof e.sign === "number" ? e.sign : undefined;
    const extras = Object.entries(e)
      .filter(([k]) => !["source", "target"].includes(k))
      .map(([k, v]) => `${k}=${typeof v === "number" ? Number(v.toPrecision(3)) : String(v)}`)
      .join(", ");
    return {
      source: String(e.source),
      target: String(e.target),
      directed: e.directed === true || type === "directed",
      sign,
      label: `${String(e.source)} → ${String(e.target)}${extras ? ` (${extras})` : ""}`,
    };
  });
  return (
    <div>
      <NetworkGraph nodes={nodes} edges={edges} height={320} ariaLabel={`network: ${str(spec.title) ?? "untitled"}`} />
      {edges.length === 0 ? <p className="mt-1 text-xs text-slate-600">No edges were retained.</p> : null}
      {edges.some((e) => e.sign !== undefined) ? <p className="mt-1 text-xs text-slate-600">Solid edges: positive sign; dashed red edges: negative sign.</p> : null}
    </div>
  );
}

function renderScatterMatrix(spec: Visualization): ReactNode | null {
  const cols = Array.isArray(spec.columns) ? (spec.columns as unknown[]).map(String) : null;
  const pts = Array.isArray(spec.points) ? (spec.points as unknown[]).filter(Array.isArray) as unknown[][] : null;
  if (!cols || !pts || cols.length < 1) return null;
  if (cols.length === 1) {
    const y = pts.map((p) => Number(p[0]));
    return <XYChart series={[{ name: cols[0], x: y.map((_, i) => i), y, mode: "points" }]} xLabel="point" yLabel={cols[0]} ariaLabel="design points" />;
  }
  const pairs: [number, number][] = [];
  for (let i = 0; i < cols.length && pairs.length < 6; i++) for (let j = i + 1; j < cols.length && pairs.length < 6; j++) pairs.push([i, j]);
  return (
    <div className="grid gap-2 sm:grid-cols-2">
      {pairs.map(([i, j]) => (
        <XYChart
          key={`${i}-${j}`}
          height={220}
          series={[{ name: `${cols[j]} vs ${cols[i]}`, x: pts.map((p) => Number(p[i])), y: pts.map((p) => Number(p[j])), mode: "points" }]}
          xLabel={cols[i]}
          yLabel={cols[j]}
          ariaLabel={`${cols[j]} against ${cols[i]}`}
        />
      ))}
    </div>
  );
}

export function renderVisualization(spec: Visualization): ReactNode | null {
  try {
    switch (spec.type) {
      case "line":
      case "scatter":
        return renderXY(spec);
      case "bar":
        return renderBar(spec);
      case "heatmap":
        return renderHeatmap(spec);
      case "network":
        return renderNetwork(spec);
      case "histogram":
        return renderHistogram(spec);
      case "scatter_matrix":
        return renderScatterMatrix(spec);
      default:
        return null;
    }
  } catch {
    return null;
  }
}

export function VizCard({ spec }: { spec: Visualization }) {
  const [showData, setShowData] = useState(false);
  const chart = renderVisualization(spec);
  return (
    <figure className="rounded-lg border border-slate-200 bg-white p-3">
      <div className="mb-2 flex items-start justify-between gap-2">
        <figcaption className="text-sm font-medium text-slate-900">
          {str(spec.title) ?? "Untitled chart"} <span className="ml-1 font-mono text-xs font-normal text-slate-500">{String(spec.type ?? "unknown")}</span>
        </figcaption>
        {chart ? (
          <button type="button" className={btn.small} onClick={() => setShowData((s) => !s)} aria-expanded={showData}>
            {showData ? "Hide data" : "View data"}
          </button>
        ) : null}
      </div>
      {chart ?? (
        <div>
          <p className="mb-1 text-xs text-slate-600">This chart kind is not rendered by the web app; its specification is shown as JSON.</p>
          <JsonView value={spec} maxHeight="16rem" />
        </div>
      )}
      {chart && showData ? (
        <div className="mt-2">
          <JsonView value={spec} maxHeight="16rem" />
        </div>
      ) : null}
    </figure>
  );
}

export function VizGrid({ specs }: { specs: Visualization[] }) {
  if (!specs.length) return <p className="text-sm text-slate-600">The module produced no charts for this run.</p>;
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      {specs.map((s, i) => (
        <VizCard key={i} spec={s} />
      ))}
    </div>
  );
}
