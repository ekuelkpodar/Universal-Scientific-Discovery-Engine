"use client";

import { useId, useMemo, useState } from "react";

export interface NetNode {
  id: string;
  label?: string;
  color?: string;
  /** Ring colour, e.g. for epistemic status. */
  ring?: string;
  radius?: number;
}

export interface NetEdge {
  source: string;
  target: string;
  label?: string;
  directed?: boolean;
  /** +1 / -1 for signed edges (drawn solid / dashed). */
  sign?: number;
  color?: string;
}

export interface NetworkGraphProps {
  nodes: NetNode[];
  edges: NetEdge[];
  ariaLabel: string;
  height?: number;
  selectedId?: string | null;
  onSelect?: (id: string | null) => void;
  showLabels?: boolean;
}

const W = 760;

/** Deterministic Fruchterman–Reingold layout (no randomness, so the same graph always looks the same). */
function layout(nodes: NetNode[], edges: NetEdge[], H: number): Map<string, { x: number; y: number }> {
  const n = nodes.length;
  const pos = nodes.map((_, i) => {
    const a = (2 * Math.PI * i) / Math.max(1, n) + i * 0.37;
    const r = 0.25 + 0.2 * ((i * 7919) % 97) / 97;
    return { x: 0.5 + r * Math.cos(a), y: 0.5 + r * Math.sin(a) };
  });
  const index = new Map(nodes.map((nd, i) => [nd.id, i]));
  const links = edges.map((e) => [index.get(e.source), index.get(e.target)]).filter((p): p is [number, number] => p[0] !== undefined && p[1] !== undefined && p[0] !== p[1]);
  const k = Math.sqrt(1 / Math.max(1, n)) * 0.9;
  const iters = n > 300 ? 120 : 250;
  let temp = 0.1;
  const disp = pos.map(() => ({ x: 0, y: 0 }));
  for (let it = 0; it < iters; it++) {
    for (const d of disp) {
      d.x = 0;
      d.y = 0;
    }
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let dx = pos[i].x - pos[j].x;
        let dy = pos[i].y - pos[j].y;
        let d2 = dx * dx + dy * dy;
        if (d2 < 1e-9) {
          dx = 1e-3 * ((i % 3) - 1 || 1);
          dy = 1e-3;
          d2 = dx * dx + dy * dy;
        }
        const f = (k * k) / d2;
        disp[i].x += dx * f;
        disp[i].y += dy * f;
        disp[j].x -= dx * f;
        disp[j].y -= dy * f;
      }
    }
    for (const [a, b] of links) {
      const dx = pos[a].x - pos[b].x;
      const dy = pos[a].y - pos[b].y;
      const d = Math.sqrt(dx * dx + dy * dy) || 1e-6;
      const f = d / k;
      disp[a].x -= dx * f;
      disp[a].y -= dy * f;
      disp[b].x += dx * f;
      disp[b].y += dy * f;
    }
    for (let i = 0; i < n; i++) {
      // gravity keeps disconnected components on screen
      disp[i].x += (0.5 - pos[i].x) * 0.6;
      disp[i].y += (0.5 - pos[i].y) * 0.6;
      const len = Math.sqrt(disp[i].x ** 2 + disp[i].y ** 2) || 1e-9;
      const step = Math.min(len, temp);
      pos[i].x += (disp[i].x / len) * step;
      pos[i].y += (disp[i].y / len) * step;
    }
    temp *= 0.975;
  }
  // fit to viewport with one uniform scale (no stretching), centred, leaving room for labels
  const xs = pos.map((p) => p.x);
  const ys = pos.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const padX = 40;
  const padRight = 120;
  const padY = 30;
  const spanX = x1 - x0 || 1;
  const spanY = y1 - y0 || 1;
  let k2 = Math.min((W - padX - padRight) / spanX, (H - 2 * padY) / spanY);
  if (n <= 3) k2 = Math.min(k2, 220 / Math.max(spanX, spanY));
  const offX = padX + (W - padX - padRight - spanX * k2) / 2;
  const offY = padY + (H - 2 * padY - spanY * k2) / 2;
  const out = new Map<string, { x: number; y: number }>();
  nodes.forEach((nd, i) => {
    out.set(nd.id, { x: offX + (pos[i].x - x0) * k2, y: offY + (pos[i].y - y0) * k2 });
  });
  return out;
}

export function NetworkGraph({ nodes, edges, ariaLabel, height = 420, selectedId, onSelect, showLabels }: NetworkGraphProps) {
  const H = height;
  const markerId = useId().replace(/:/g, "");
  const pos = useMemo(() => layout(nodes, edges, H), [nodes, edges, H]);
  const [hover, setHover] = useState<string | null>(null);
  const labels = showLabels ?? nodes.length <= 40;
  const active = hover ?? selectedId ?? null;
  const neighbours = useMemo(() => {
    const s = new Set<string>();
    if (active) {
      for (const e of edges) {
        if (e.source === active) s.add(e.target);
        if (e.target === active) s.add(e.source);
      }
    }
    return s;
  }, [active, edges]);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full rounded-md bg-slate-50" role="group" aria-label={ariaLabel} onClick={() => onSelect?.(null)}>
      <defs>
        <marker id={markerId} viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="#64748b" />
        </marker>
      </defs>
      <g>
        {edges.map((e, i) => {
          const a = pos.get(e.source);
          const b = pos.get(e.target);
          if (!a || !b) return null;
          const rB = (nodes.find((nd) => nd.id === e.target)?.radius ?? 6) + 2;
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const d = Math.sqrt(dx * dx + dy * dy) || 1;
          const ex = e.directed ? b.x - (dx / d) * rB : b.x;
          const ey = e.directed ? b.y - (dy / d) * rB : b.y;
          const dim = active && e.source !== active && e.target !== active;
          return (
            <line
              key={i}
              x1={a.x}
              y1={a.y}
              x2={ex}
              y2={ey}
              stroke={e.color ?? (e.sign !== undefined && e.sign < 0 ? "#b91c1c" : "#64748b")}
              strokeOpacity={dim ? 0.25 : 0.7}
              strokeWidth={1.5}
              strokeDasharray={e.sign !== undefined && e.sign < 0 ? "5 3" : undefined}
              markerEnd={e.directed ? `url(#${markerId})` : undefined}
            >
              {e.label ? <title>{e.label}</title> : null}
            </line>
          );
        })}
      </g>
      <g>
        {nodes.map((nd) => {
          const p = pos.get(nd.id);
          if (!p) return null;
          const r = nd.radius ?? 6;
          const isSel = selectedId === nd.id;
          const dim = active && active !== nd.id && !neighbours.has(nd.id);
          const label = nd.label ?? nd.id;
          return (
            <g
              key={nd.id}
              transform={`translate(${p.x} ${p.y})`}
              opacity={dim ? 0.45 : 1}
              tabIndex={onSelect ? 0 : undefined}
              role={onSelect ? "button" : undefined}
              aria-label={onSelect ? `${label}` : undefined}
              aria-pressed={onSelect ? isSel : undefined}
              className={onSelect ? "cursor-pointer focus:outline-none [&:focus>circle.ring]:stroke-[3] [&:focus>circle.ring]:stroke-teal-700" : undefined}
              onPointerEnter={() => setHover(nd.id)}
              onPointerLeave={() => setHover(null)}
              onClick={(ev) => {
                ev.stopPropagation();
                onSelect?.(nd.id);
              }}
              onKeyDown={(ev) => {
                if (ev.key === "Enter" || ev.key === " ") {
                  ev.preventDefault();
                  onSelect?.(nd.id);
                }
              }}
            >
              <circle className="ring" r={r + 2.5} fill="none" stroke={isSel ? "#0f172a" : nd.ring ?? "transparent"} strokeWidth={isSel ? 2.5 : 2} />
              <circle r={r} fill={nd.color ?? "#257de0"} stroke="#fff" strokeWidth={1.5} />
              <title>{label}</title>
              {labels || hover === nd.id || isSel ? (
                <text x={r + 4} y={0} dy="0.32em" fontSize={nodes.length <= 12 ? 14 : 11} fill="#0f172a" stroke="#f8fafc" strokeWidth={3} paintOrder="stroke">
                  {label.length > 28 ? `${label.slice(0, 27)}…` : label}
                </text>
              ) : null}
            </g>
          );
        })}
      </g>
    </svg>
  );
}
