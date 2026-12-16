"use client";

import { useState } from "react";
import { extent, fmtTick, makeScale, SERIES_COLORS } from "./scale";

export interface BarChartProps {
  labels: string[];
  values: number[];
  errorLow?: number[];
  errorHigh?: number[];
  xLabel?: string;
  yLabel?: string;
  marker?: { x: number; label: string } | null;
  /** Numeric bin edges (histogram mode): bars sit between edges[i] and edges[i+1]. */
  edges?: number[];
  ariaLabel: string;
  height?: number;
  logY?: boolean;
}

const W = 640;
const M = { top: 12, right: 16, bottom: 52, left: 60 };

export function BarChart({ labels, values, errorLow, errorHigh, xLabel, yLabel, marker, edges, ariaLabel, height = 280, logY }: BarChartProps) {
  const [hover, setHover] = useState<number | null>(null);
  const H = height;
  const n = values.length;
  const all = values.concat(errorLow ?? [], errorHigh ?? []).filter((v) => Number.isFinite(v) && (!logY || v > 0));
  const [lo0, hi0] = extent(all);
  const lo = logY ? lo0 : Math.min(0, lo0);
  const hi = logY ? hi0 : Math.max(0, hi0);
  const sy = makeScale([lo, hi], [H - M.bottom, M.top], !!logY, 0.02);
  const plotW = W - M.left - M.right;
  let xPos: (i: number) => { x: number; w: number };
  let sxEdge: ((v: number) => number) | null = null;
  if (edges && edges.length === n + 1) {
    const e0 = edges[0];
    const e1 = edges[n];
    sxEdge = (v: number) => M.left + ((v - e0) / (e1 - e0 || 1)) * plotW;
    xPos = (i) => ({ x: sxEdge!(edges[i]) + 1, w: Math.max(1, sxEdge!(edges[i + 1]) - sxEdge!(edges[i]) - 2) });
  } else {
    const band = plotW / Math.max(1, n);
    const w = Math.max(1, Math.min(48, band * 0.7));
    xPos = (i) => ({ x: M.left + band * i + (band - w) / 2, w });
  }
  const base = logY ? H - M.bottom : sy(0);
  const labelEvery = Math.max(1, Math.ceil(n / 12));
  const edgeTicks = sxEdge && edges ? makeScale([edges[0], edges[n]], [0, 1], false, 0).ticks.filter((t) => t >= edges[0] && t <= edges[n]) : [];

  return (
    <figure className="w-full">
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={ariaLabel} onPointerLeave={() => setHover(null)}>
          {sy.ticks.map((t) => (
            <g key={t}>
              <line x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} stroke="#e2e8f0" />
              <text x={M.left - 6} y={sy(t)} dy="0.32em" textAnchor="end" fontSize="11" fill="#475569">
                {fmtTick(t)}
              </text>
            </g>
          ))}
          <line x1={M.left} x2={W - M.right} y1={base} y2={base} stroke="#94a3b8" />
          {values.map((v, i) => {
            if (!Number.isFinite(v) || (logY && v <= 0)) return null;
            const { x, w } = xPos(i);
            const y = sy(v);
            const top = Math.min(y, base);
            const h = Math.max(1, Math.abs(base - y));
            const r = Math.min(4, w / 2, h);
            const up = y <= base;
            // rounded data-end, square at the baseline
            const d = up
              ? `M${x},${base} V${top + r} Q${x},${top} ${x + r},${top} H${x + w - r} Q${x + w},${top} ${x + w},${top + r} V${base} Z`
              : `M${x},${base} V${top + h - r} Q${x},${top + h} ${x + r},${top + h} H${x + w - r} Q${x + w},${top + h} ${x + w},${top + h - r} V${base} Z`;
            return (
              <g key={i}>
                <path d={d} fill={SERIES_COLORS[0]} fillOpacity={hover === null || hover === i ? 1 : 0.55} />
                <rect x={x - 2} y={M.top} width={w + 4} height={H - M.top - M.bottom} fill="transparent" onPointerEnter={() => setHover(i)} />
                {errorLow && errorHigh && Number.isFinite(errorLow[i]) && Number.isFinite(errorHigh[i]) ? (
                  <g stroke="#0f172a" strokeWidth={1.25} pointerEvents="none">
                    <line x1={x + w / 2} x2={x + w / 2} y1={sy(errorLow[i])} y2={sy(errorHigh[i])} />
                    <line x1={x + w / 2 - 4} x2={x + w / 2 + 4} y1={sy(errorLow[i])} y2={sy(errorLow[i])} />
                    <line x1={x + w / 2 - 4} x2={x + w / 2 + 4} y1={sy(errorHigh[i])} y2={sy(errorHigh[i])} />
                  </g>
                ) : null}
                {!sxEdge && i % labelEvery === 0 ? (
                  <text x={x + w / 2} y={H - M.bottom + 14} textAnchor="middle" fontSize="11" fill="#475569">
                    {labels[i].length > 12 ? `${labels[i].slice(0, 11)}…` : labels[i]}
                  </text>
                ) : null}
              </g>
            );
          })}
          {sxEdge
            ? edgeTicks.map((t) => (
                <text key={t} x={sxEdge!(t)} y={H - M.bottom + 14} textAnchor="middle" fontSize="11" fill="#475569">
                  {fmtTick(t)}
                </text>
              ))
            : null}
          {marker && sxEdge ? (
            <g>
              <line x1={sxEdge(marker.x)} x2={sxEdge(marker.x)} y1={M.top} y2={H - M.bottom} stroke="#ec4647" strokeWidth={2} strokeDasharray="5 3" />
              <text x={sxEdge(marker.x) + 4} y={M.top + 12} fontSize="11" fill="#7f1d1d">
                {marker.label}
              </text>
            </g>
          ) : null}
          {xLabel ? (
            <text x={(M.left + W - M.right) / 2} y={H - 8} textAnchor="middle" fontSize="12" fill="#334155">
              {xLabel}
            </text>
          ) : null}
          {yLabel ? (
            <text transform={`translate(14 ${(M.top + H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill="#334155">
              {yLabel}
              {logY ? " (log)" : ""}
            </text>
          ) : null}
        </svg>
        {hover !== null ? (
          <div className="pointer-events-none absolute right-2 top-2 rounded border border-slate-300 bg-white/95 px-2 py-1 font-mono text-xs text-slate-900 shadow">
            {labels[hover]}: {fmtTick(values[hover])}
            {errorLow && errorHigh ? ` [${fmtTick(errorLow[hover])}, ${fmtTick(errorHigh[hover])}]` : ""}
          </div>
        ) : null}
      </div>
    </figure>
  );
}
