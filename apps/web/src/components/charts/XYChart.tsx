"use client";

import { useId, useMemo, useRef, useState } from "react";
import { extent, fmtTick, makeScale, seriesColor } from "./scale";

export interface XYSeries {
  name: string;
  x: number[];
  y: number[];
  mode: "line" | "points";
  color?: string;
  dashed?: boolean;
  /** Per-point category for colouring points (e.g. cluster labels). */
  groups?: (string | number)[];
}

export interface RefLine {
  y: number;
  label: string;
}

export interface XYChartProps {
  series: XYSeries[];
  xLabel?: string;
  yLabel?: string;
  refLines?: RefLine[];
  highlight?: Set<number>;
  highlightLabel?: string;
  logX?: boolean;
  logY?: boolean;
  height?: number;
  ariaLabel: string;
  xCategories?: string[];
}

const W = 640;
const M = { top: 12, right: 16, bottom: 44, left: 60 };

export function XYChart({ series, xLabel, yLabel, refLines = [], highlight, highlightLabel = "flagged", logX, logY, height = 300, ariaLabel, xCategories }: XYChartProps) {
  const clipId = useId().replace(/:/g, "");
  const svgRef = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<{ px: number; py: number; lines: string[] } | null>(null);
  const H = height;

  const groupNames = useMemo(() => {
    const names: string[] = [];
    for (const s of series) for (const g of s.groups ?? []) if (!names.includes(String(g))) names.push(String(g));
    return names.sort((a, b) => (Number(a) - Number(b)) || a.localeCompare(b));
  }, [series]);

  const { sx, sy } = useMemo(() => {
    const xs = series.flatMap((s) => s.x).filter((v) => !logX || v > 0);
    const ys = series.flatMap((s) => s.y).concat(refLines.map((r) => r.y)).filter((v) => !logY || v > 0);
    return { sx: makeScale(extent(xs), [M.left, W - M.right], !!logX), sy: makeScale(extent(ys), [H - M.bottom, M.top], !!logY) };
  }, [series, refLines, logX, logY, H]);

  const ok = (x: number, y: number) => Number.isFinite(x) && Number.isFinite(y) && (!logX || x > 0) && (!logY || y > 0);

  function onMove(ev: React.PointerEvent<SVGSVGElement>) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * W;
    const py = ((ev.clientY - rect.top) / rect.height) * H;
    let best: { d: number; s: XYSeries; i: number } | null = null;
    for (const s of series) {
      const n = s.x.length;
      const stride = Math.max(1, Math.floor(n / 4000));
      for (let i = 0; i < n; i += stride) {
        if (!ok(s.x[i], s.y[i])) continue;
        const dx = sx(s.x[i]) - px;
        const dy = s.mode === "line" ? (sy(s.y[i]) - py) * 0.25 : sy(s.y[i]) - py;
        const d = dx * dx + dy * dy;
        if (!best || d < best.d) best = { d, s, i };
      }
    }
    if (!best || best.d > 40 * 40) {
      setHover(null);
      return;
    }
    const { s, i } = best;
    const xv = xCategories ? xCategories[s.x[i]] ?? fmtTick(s.x[i]) : fmtTick(s.x[i]);
    const lines = [`${xLabel || "x"}: ${xv}`];
    if (s.mode === "line") {
      for (const t of series) {
        if (t.mode !== "line") continue;
        const j = t.x.indexOf(s.x[i]);
        if (j >= 0 && Number.isFinite(t.y[j])) lines.push(`${t.name}: ${fmtTick(t.y[j])}`);
      }
    } else {
      lines.push(`${s.name}: ${fmtTick(s.y[i])}`);
      if (s.groups) lines.push(`group: ${s.groups[i]}`);
      if (highlight?.has(i)) lines.push(highlightLabel);
    }
    setHover({ px: sx(s.x[i]), py: sy(s.y[i]), lines });
  }

  const showLegend = series.length > 1 || groupNames.length > 1 || refLines.length > 0 || (highlight && highlight.size > 0);

  return (
    <figure className="w-full">
      <div className="relative">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full touch-none select-none"
          role="img"
          aria-label={ariaLabel}
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={M.left} y={M.top} width={W - M.left - M.right} height={H - M.top - M.bottom} />
            </clipPath>
          </defs>
          {/* grid + axes */}
          {sy.ticks.map((t) => (
            <g key={`y${t}`}>
              <line x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} stroke="#e2e8f0" />
              <text x={M.left - 6} y={sy(t)} dy="0.32em" textAnchor="end" fontSize="11" fill="#475569">
                {fmtTick(t)}
              </text>
            </g>
          ))}
          {(xCategories ? xCategories.map((_, i) => i) : sx.ticks).map((t) => (
            <g key={`x${t}`}>
              <line x1={sx(t)} x2={sx(t)} y1={H - M.bottom} y2={H - M.bottom + 4} stroke="#94a3b8" />
              <text x={sx(t)} y={H - M.bottom + 16} textAnchor="middle" fontSize="11" fill="#475569">
                {xCategories ? xCategories[t] : fmtTick(t)}
              </text>
            </g>
          ))}
          <line x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} stroke="#94a3b8" />
          <line x1={M.left} x2={M.left} y1={M.top} y2={H - M.bottom} stroke="#94a3b8" />
          {xLabel ? (
            <text x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle" fontSize="12" fill="#334155">
              {xLabel}
              {logX ? " (log)" : ""}
            </text>
          ) : null}
          {yLabel ? (
            <text transform={`translate(14 ${(M.top + H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill="#334155">
              {yLabel}
              {logY ? " (log)" : ""}
            </text>
          ) : null}
          <g clipPath={`url(#${clipId})`}>
            {refLines.map((r, i) => (
              <g key={`r${i}`}>
                <line x1={M.left} x2={W - M.right} y1={sy(r.y)} y2={sy(r.y)} stroke="#475569" strokeDasharray="5 4" strokeWidth={1.5} />
                <text x={W - M.right - 4} y={sy(r.y) - 4} textAnchor="end" fontSize="11" fill="#334155">
                  {r.label}
                </text>
              </g>
            ))}
            {series.map((s, si) => {
              const color = s.color ?? seriesColor(si);
              if (s.mode === "line") {
                let d = "";
                let pen = false;
                for (let i = 0; i < s.x.length; i++) {
                  if (!ok(s.x[i], s.y[i])) {
                    pen = false;
                    continue;
                  }
                  d += `${pen ? "L" : "M"}${sx(s.x[i]).toFixed(1)},${sy(s.y[i]).toFixed(1)}`;
                  pen = true;
                }
                return <path key={si} d={d} fill="none" stroke={color} strokeWidth={2} strokeDasharray={s.dashed ? "6 4" : undefined} strokeLinejoin="round" />;
              }
              return (
                <g key={si}>
                  {s.x.map((x, i) =>
                    ok(x, s.y[i]) ? (
                      <circle
                        key={i}
                        cx={sx(x)}
                        cy={sy(s.y[i])}
                        r={highlight?.has(i) ? 4.5 : 3}
                        fill={s.groups ? seriesColor(groupNames.indexOf(String(s.groups[i]))) : color}
                        fillOpacity={highlight && highlight.size && !highlight.has(i) ? 0.35 : 0.8}
                        stroke={highlight?.has(i) ? "#0f172a" : "#fff"}
                        strokeWidth={highlight?.has(i) ? 1.5 : 0.75}
                      />
                    ) : null,
                  )}
                </g>
              );
            })}
          </g>
          {hover ? <circle cx={hover.px} cy={hover.py} r={5} fill="none" stroke="#0f172a" strokeWidth={1.5} pointerEvents="none" /> : null}
        </svg>
        {hover ? (
          <div
            className="pointer-events-none absolute z-10 rounded border border-slate-300 bg-white/95 px-2 py-1 text-xs text-slate-900 shadow"
            style={{ left: `${(hover.px / W) * 100}%`, top: `${(hover.py / H) * 100}%`, transform: `translate(${hover.px > W * 0.7 ? "-110%" : "10px"}, -110%)` }}
          >
            {hover.lines.map((l) => (
              <div key={l} className="whitespace-nowrap font-mono">
                {l}
              </div>
            ))}
          </div>
        ) : null}
      </div>
      {showLegend ? (
        <figcaption className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-700">
          {groupNames.length > 1
            ? groupNames.map((g, i) => (
                <span key={`g${g}`} className="inline-flex items-center gap-1">
                  <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: seriesColor(i) }} />
                  group {g}
                </span>
              ))
            : series.map((s, i) => (
                <span key={s.name} className="inline-flex items-center gap-1">
                  <span
                    aria-hidden="true"
                    className={s.mode === "line" ? "inline-block h-0.5 w-4" : "inline-block h-2.5 w-2.5 rounded-full"}
                    style={{ background: s.color ?? seriesColor(i) }}
                  />
                  {s.name}
                  {s.dashed ? " (dashed)" : ""}
                </span>
              ))}
          {refLines.map((r) => (
            <span key={r.label} className="inline-flex items-center gap-1">
              <span aria-hidden="true" className="inline-block w-4 border-t-2 border-dashed border-slate-600" />
              {r.label}
            </span>
          ))}
          {highlight && highlight.size ? (
            <span className="inline-flex items-center gap-1">
              <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-full border-2 border-slate-900" />
              {highlightLabel} ({highlight.size})
            </span>
          ) : null}
        </figcaption>
      ) : null}
    </figure>
  );
}
