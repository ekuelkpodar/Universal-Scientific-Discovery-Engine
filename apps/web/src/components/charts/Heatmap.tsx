"use client";

import { useState } from "react";
import { fmtTick } from "./scale";

export interface HeatmapProps {
  z: (number | null)[][];
  xLabels: string[];
  yLabels: string[];
  ariaLabel: string;
}

// Sequential (one hue, light -> dark) and diverging (two hues, grey midpoint) ramps.
const SEQ = ["#eff6ff", "#bfdbfe", "#7cb4ef", "#3b82f6", "#1d4ed8", "#1e3a8a"];
const DIV_NEG = ["#f4f4f5", "#fbd5c4", "#f4a582", "#d6604d", "#b2182b"];
const DIV_POS = ["#f4f4f5", "#c6dbef", "#92c5de", "#4393c3", "#2166ac"];

function lerpRamp(ramp: string[], t: number): string {
  const c = Math.max(0, Math.min(1, t)) * (ramp.length - 1);
  const i = Math.floor(c);
  const j = Math.min(ramp.length - 1, i + 1);
  const f = c - i;
  const a = parseInt(ramp[i].slice(1), 16);
  const b = parseInt(ramp[j].slice(1), 16);
  const mix = (sh: number) => Math.round(((a >> sh) & 255) * (1 - f) + ((b >> sh) & 255) * f);
  return `rgb(${mix(16)},${mix(8)},${mix(0)})`;
}

export function Heatmap({ z, xLabels, yLabels, ariaLabel }: HeatmapProps) {
  const [hover, setHover] = useState<[number, number] | null>(null);
  const vals = z.flat().filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const lo = vals.length ? Math.min(...vals) : 0;
  const hi = vals.length ? Math.max(...vals) : 1;
  const diverging = lo < 0 && hi > 0;
  const absMax = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
  const color = (v: number | null) => {
    if (v === null || !Number.isFinite(v)) return "#ffffff";
    if (diverging) return v < 0 ? lerpRamp(DIV_NEG, -v / absMax) : lerpRamp(DIV_POS, v / absMax);
    return lerpRamp(SEQ, hi === lo ? 0.5 : (v - lo) / (hi - lo));
  };
  const rows = z.length;
  const cols = Math.max(...z.map((r) => r.length), 1);
  const labelW = Math.min(140, Math.max(40, ...yLabels.map((l) => l.length * 6.5)));
  const cell = Math.max(14, Math.min(56, (600 - labelW) / cols));
  const longest = Math.max(1, ...xLabels.map((l) => Math.min(l.length, 16)));
  // labels are rotated -45°, so they need ~0.71 × their length both upwards and to the right
  const rotate = longest > 3;
  const top = rotate ? Math.min(110, Math.max(24, longest * 5 + 14)) : 22;
  const W = labelW + cols * cell + Math.max(8, longest * 5);
  const H = top + rows * cell + 8;
  const showText = cell >= 34 && rows * cols <= 144;

  return (
    <figure className="w-full">
      <div className="relative overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W * 1.2 }} className="h-auto w-full" role="img" aria-label={ariaLabel} onPointerLeave={() => setHover(null)}>
          {xLabels.map((l, j) => (
            <text key={`x${j}`} transform={`translate(${labelW + j * cell + cell / 2} ${top - 6})${rotate ? " rotate(-45)" : ""}`} textAnchor={rotate ? "start" : "middle"} fontSize="11" fill="#334155">
              {l.length > 16 ? `${l.slice(0, 15)}…` : l}
            </text>
          ))}
          {yLabels.map((l, i) => (
            <text key={`y${i}`} x={labelW - 6} y={top + i * cell + cell / 2} dy="0.32em" textAnchor="end" fontSize="11" fill="#334155">
              {l.length > 20 ? `${l.slice(0, 19)}…` : l}
            </text>
          ))}
          {z.map((row, i) =>
            row.map((v, j) => (
              <g key={`${i}-${j}`} onPointerEnter={() => setHover([i, j])}>
                <rect x={labelW + j * cell + 1} y={top + i * cell + 1} width={cell - 2} height={cell - 2} rx={2} fill={color(v)} stroke={hover && hover[0] === i && hover[1] === j ? "#0f172a" : "none"} />
                {showText && typeof v === "number" ? (
                  <text x={labelW + j * cell + cell / 2} y={top + i * cell + cell / 2} dy="0.32em" textAnchor="middle" fontSize="10" fill={Math.abs(diverging ? v / absMax : (v - lo) / (hi - lo || 1)) > 0.6 ? "#fff" : "#0f172a"}>
                    {fmtTick(v)}
                  </text>
                ) : null}
              </g>
            )),
          )}
        </svg>
        {hover ? (
          <div className="pointer-events-none absolute right-2 top-2 rounded border border-slate-300 bg-white/95 px-2 py-1 font-mono text-xs text-slate-900 shadow">
            {yLabels[hover[0]] ?? hover[0]} × {xLabels[hover[1]] ?? hover[1]}: {fmtTick(z[hover[0]][hover[1]] ?? NaN)}
          </div>
        ) : null}
      </div>
      <figcaption className="mt-1 flex items-center gap-2 text-xs text-slate-700">
        <span className="font-mono">{fmtTick(diverging ? -absMax : lo)}</span>
        <span
          aria-hidden="true"
          className="inline-block h-2.5 w-32 rounded"
          style={{
            background: diverging ? `linear-gradient(to right, ${[...DIV_NEG].reverse().join(",")}, ${DIV_POS.slice(1).join(",")})` : `linear-gradient(to right, ${SEQ.join(",")})`,
          }}
        />
        <span className="font-mono">{fmtTick(diverging ? absMax : hi)}</span>
        <span>{diverging ? "diverging scale, grey = 0" : "sequential scale"}</span>
      </figcaption>
    </figure>
  );
}
