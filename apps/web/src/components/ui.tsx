"use client";

import Link from "next/link";
import { useState, type ReactNode } from "react";
import { ApiError } from "@/lib/errors";
import { epistemicStyle, moduleStatusStyle, RUN_STATUS } from "@/lib/status";
import { fmtNumber, isPlainObject } from "@/lib/format";

export const btn = {
  primary:
    "inline-flex items-center justify-center gap-2 rounded-md bg-teal-700 px-3.5 py-2 text-sm font-medium text-white shadow-sm hover:bg-teal-800 disabled:cursor-not-allowed disabled:bg-slate-300 disabled:text-slate-600",
  secondary:
    "inline-flex items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-800 shadow-sm hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50",
  danger:
    "inline-flex items-center justify-center gap-2 rounded-md border border-red-300 bg-white px-3.5 py-2 text-sm font-medium text-red-800 hover:bg-red-50 disabled:cursor-not-allowed disabled:opacity-50",
  small:
    "inline-flex items-center justify-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50",
};

export const inputCls =
  "block w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900 shadow-sm placeholder:text-slate-500 disabled:bg-slate-100";
export const labelCls = "block text-sm font-medium text-slate-800";
export const hintCls = "mt-1 text-xs text-slate-600";

export function PageHeader({ title, description, actions }: { title: string; description?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
      <div className="min-w-0">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">{title}</h1>
        {description ? <div className="mt-1 max-w-3xl text-sm text-slate-600">{description}</div> : null}
      </div>
      {actions ? <div className="flex flex-wrap gap-2">{actions}</div> : null}
    </header>
  );
}

export function Card({ title, children, actions, className = "", id }: { title?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string; id?: string }) {
  return (
    <section id={id} className={`rounded-lg border border-slate-200 bg-white shadow-sm ${className}`} aria-labelledby={id && title ? `${id}-title` : undefined}>
      {title || actions ? (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
          {title ? (
            <h2 id={id ? `${id}-title` : undefined} className="text-sm font-semibold uppercase tracking-wide text-slate-700">
              {title}
            </h2>
          ) : (
            <span />
          )}
          {actions}
        </div>
      ) : null}
      <div className="p-4">{children}</div>
    </section>
  );
}

function Pill({ className, children, title }: { className: string; children: ReactNode; title?: string }) {
  return (
    <span title={title} className={`inline-flex items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 text-xs font-medium ${className}`}>
      {children}
    </span>
  );
}

export function EpistemicBadge({ status }: { status: string | null | undefined }) {
  const s = epistemicStyle(status);
  return (
    <Pill className={s.badge} title={`Epistemic status: ${s.label}. ${s.explanation}`}>
      <span aria-hidden="true" className="inline-block h-2 w-2 rounded-full" style={{ background: s.color }} />
      <span className="sr-only">Epistemic status: </span>
      {s.label}
    </Pill>
  );
}

export function ModuleStatusBadge({ status }: { status: string }) {
  const s = moduleStatusStyle(status);
  return (
    <Pill className={s.badge} title={s.explanation}>
      <span className="sr-only">Module status: </span>
      {s.label}
    </Pill>
  );
}

export function RunStatusBadge({ status }: { status: string }) {
  const s = RUN_STATUS[status] ?? { label: status, badge: "bg-white text-slate-700 border-slate-300", explanation: "" };
  return (
    <Pill className={s.badge} title={s.explanation || undefined}>
      {s.label}
    </Pill>
  );
}

export function Tag({ children }: { children: ReactNode }) {
  return <span className="inline-flex items-center rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-700">{children}</span>;
}

export function ErrorBox({ error, title = "Request failed" }: { error: unknown; title?: string }) {
  if (!error) return null;
  const isApi = error instanceof ApiError;
  const message = error instanceof Error ? error.message : String(error);
  const lines = isApi ? error.detailLines() : [];
  return (
    <div role="alert" className="rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-900">
      <p className="font-semibold">
        {title}
        {isApi && error.status ? ` (HTTP ${error.status}, ${error.code})` : ""}
      </p>
      <p className="mt-1 whitespace-pre-wrap">{message}</p>
      {lines.length ? (
        <ul className="mt-1 list-disc pl-5">
          {lines.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      ) : null}
      {isApi && error.requestId ? (
        <p className="mt-1 text-xs text-red-800">
          Request ID: <span className="font-mono">{error.requestId}</span>
        </p>
      ) : null}
    </div>
  );
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <p role="status" className="flex items-center gap-2 text-sm text-slate-600">
      <span aria-hidden="true" className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-slate-300 border-t-teal-700" />
      {label}
    </p>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-md border border-dashed border-slate-300 bg-slate-50 p-5 text-sm text-slate-700">
      <p className="font-medium text-slate-900">{title}</p>
      {children ? <div className="mt-1">{children}</div> : null}
    </div>
  );
}

export function Notice({ tone = "info", title, children }: { tone?: "info" | "warning" | "approval"; title?: string; children: ReactNode }) {
  const cls =
    tone === "warning"
      ? "border-amber-300 bg-amber-50 text-amber-950"
      : tone === "approval"
        ? "border-violet-300 bg-violet-50 text-violet-950"
        : "border-sky-300 bg-sky-50 text-sky-950";
  return (
    <div className={`rounded-md border p-3 text-sm ${cls}`} role={tone === "info" ? "note" : "alert"}>
      {title ? <p className="font-semibold">{title}</p> : null}
      <div className={title ? "mt-1" : ""}>{children}</div>
    </div>
  );
}

export function JsonView({ value, maxHeight = "24rem" }: { value: unknown; maxHeight?: string }) {
  return (
    <pre className="overflow-auto rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-800" style={{ maxHeight }}>
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

export function Collapsible({ summary, children, defaultOpen = false }: { summary: ReactNode; children: ReactNode; defaultOpen?: boolean }) {
  return (
    <details className="group rounded-md border border-slate-200 bg-white" open={defaultOpen}>
      <summary className="cursor-pointer select-none px-3 py-2 text-sm font-medium text-slate-800 hover:bg-slate-50">{summary}</summary>
      <div className="border-t border-slate-100 p-3">{children}</div>
    </details>
  );
}

export function KeyValue({ items }: { items: [ReactNode, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[minmax(8rem,max-content)_1fr] gap-x-4 gap-y-1.5 text-sm">
      {items.map(([k, v], i) => (
        <div key={i} className="contents">
          <dt className="text-slate-600">{k}</dt>
          <dd className="min-w-0 break-words text-slate-900">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Render an arbitrary metric value compactly: numbers formatted, small objects as nested tables, big ones as JSON. */
export function ValueCell({ value }: { value: unknown }) {
  if (value === null || value === undefined || typeof value === "number" || typeof value === "boolean") {
    return <span className="font-mono tabular-nums">{fmtNumber(value)}</span>;
  }
  if (typeof value === "string") return <span className="break-words">{value}</span>;
  if (Array.isArray(value) && value.length <= 8 && value.every((x) => typeof x !== "object" || x === null)) {
    return <span className="font-mono">[{value.map((x) => fmtNumber(x)).join(", ")}]</span>;
  }
  if (isPlainObject(value) && Object.keys(value).length <= 8 && Object.values(value).every((x) => typeof x !== "object" || x === null)) {
    return (
      <span className="flex flex-wrap gap-x-3 gap-y-0.5">
        {Object.entries(value).map(([k, v]) => (
          <span key={k}>
            <span className="text-slate-600">{k}:</span> <span className="font-mono">{fmtNumber(v)}</span>
          </span>
        ))}
      </span>
    );
  }
  return <JsonInline value={value} />;
}

function JsonInline({ value }: { value: unknown }) {
  const [open, setOpen] = useState(false);
  const size = Array.isArray(value) ? `${value.length} items` : isPlainObject(value) ? `${Object.keys(value).length} keys` : "";
  return (
    <span>
      <button type="button" className={btn.small} onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        {open ? "Hide" : "Show"} JSON ({size})
      </button>
      {open ? (
        <span className="mt-1 block">
          <JsonView value={value} maxHeight="16rem" />
        </span>
      ) : null}
    </span>
  );
}

export function MetricsTable({ metrics }: { metrics: Record<string, unknown> }) {
  const entries = Object.entries(metrics);
  if (!entries.length) return <p className="text-sm text-slate-600">The module reported no metrics.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <caption className="sr-only">Metrics reported by the module</caption>
        <thead>
          <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
            <th scope="col" className="py-1.5 pr-4 font-medium">Metric</th>
            <th scope="col" className="py-1.5 font-medium">Value</th>
          </tr>
        </thead>
        <tbody>
          {entries.map(([k, v]) => (
            <tr key={k} className="border-b border-slate-100 align-top">
              <th scope="row" className="py-1.5 pr-4 font-mono text-xs font-normal text-slate-700">{k}</th>
              <td className="py-1.5 text-slate-900">
                <ValueCell value={v} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function IdLink({ href, id }: { href: string; id: string }) {
  return (
    <Link href={href} className="font-mono text-xs text-teal-800 underline decoration-teal-300 underline-offset-2 hover:decoration-teal-700">
      {id}
    </Link>
  );
}

export function ProgressBar({ value, label }: { value: number | null; label: string }) {
  const pct = value === null ? null : Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div>
      <div
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct ?? undefined}
        className="h-2 w-full overflow-hidden rounded-full bg-slate-200"
      >
        <div className="h-full rounded-full bg-teal-600 transition-all" style={{ width: `${pct ?? 0}%` }} />
      </div>
    </div>
  );
}

export function List({ items, empty = "None stated." }: { items: string[] | undefined; empty?: string }) {
  if (!items || items.length === 0) return <p className="text-sm italic text-slate-600">{empty}</p>;
  return (
    <ul className="list-disc space-y-0.5 pl-5 text-sm text-slate-800">
      {items.map((s, i) => (
        <li key={i}>{s}</li>
      ))}
    </ul>
  );
}
