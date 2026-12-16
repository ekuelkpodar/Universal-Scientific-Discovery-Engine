/** Minimal scale and tick helpers for the hand-written SVG charts. */

export const SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
export const OTHER_COLOR = "#94a3b8";

export function seriesColor(i: number): string {
  return i < SERIES_COLORS.length ? SERIES_COLORS[i] : OTHER_COLOR;
}

export interface Scale {
  (v: number): number;
  domain: [number, number];
  ticks: number[];
  log: boolean;
}

export function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (lo === hi) return [lo];
  const span = hi - lo;
  const step0 = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const start = Math.ceil(lo / step) * step;
  const out: number[] = [];
  for (let v = start; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

export function extent(values: number[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (Number.isFinite(v)) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  if (lo === Infinity) return [0, 1];
  if (lo === hi) {
    const pad = lo === 0 ? 1 : Math.abs(lo) * 0.1;
    return [lo - pad, hi + pad];
  }
  return [lo, hi];
}

export function makeScale(dom: [number, number], range: [number, number], log = false, pad = 0.04): Scale {
  let [lo, hi] = dom;
  if (log) {
    lo = Math.log10(Math.max(lo, 1e-300));
    hi = Math.log10(Math.max(hi, 1e-300));
    if (lo === hi) {
      lo -= 0.5;
      hi += 0.5;
    }
  }
  const p = (hi - lo) * pad;
  lo -= p;
  hi += p;
  const [r0, r1] = range;
  const f = ((v: number) => {
    const t = log ? Math.log10(Math.max(v, 1e-300)) : v;
    return r0 + ((t - lo) / (hi - lo)) * (r1 - r0);
  }) as Scale;
  f.domain = [lo, hi];
  f.log = log;
  if (log) {
    const t: number[] = [];
    for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) t.push(Math.pow(10, e));
    f.ticks = t.length >= 2 ? t : niceTicks(Math.pow(10, lo), Math.pow(10, hi), 4).filter((v) => v > 0);
  } else {
    f.ticks = niceTicks(lo, hi, 5);
  }
  return f;
}

export function fmtTick(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e5 || a < 1e-3) return v.toExponential(0);
  return Number(v.toPrecision(4)).toString();
}

export function toNumbers(v: unknown): number[] | null {
  if (!Array.isArray(v)) return null;
  const out: number[] = [];
  for (const x of v) {
    if (typeof x === "number") out.push(x);
    else if (x === null) out.push(NaN);
    else return null;
  }
  return out;
}
