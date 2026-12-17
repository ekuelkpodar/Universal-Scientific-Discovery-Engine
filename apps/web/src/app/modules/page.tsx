"use client";

import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { moduleStatusStyle, MODULE_STATUS_ORDER } from "@/lib/status";
import { titleCase } from "@/lib/format";
import type { ModuleDescriptor } from "@/lib/types";
import { ErrorBox, inputCls, labelCls, Loading, ModuleStatusBadge, PageHeader } from "@/components/ui";
import { ModuleStatusLegend } from "@/components/legends";

function ModuleTile({ m }: { m: ModuleDescriptor }) {
  const st = moduleStatusStyle(m.status);
  return (
    <li className={`flex flex-col rounded-lg border bg-white p-4 shadow-sm ${st.runnable ? "border-slate-200" : "border-dashed border-slate-300 bg-slate-50"}`}>
      <div className="flex items-start justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">
          <span className="mr-1 font-mono text-xs text-slate-500">{m.number}.</span>
          <Link href={`/modules/${m.id}`} className="hover:underline">
            {m.name}
          </Link>
        </h3>
        <ModuleStatusBadge status={m.status} />
      </div>
      <div className="flex-1">
        <p className="mt-1 line-clamp-3 text-xs text-slate-700">
          {m.description || <span className="italic text-slate-500">{m.limitations[0] ?? "No description."}</span>}
        </p>
      </div>
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <span>
          {m.algorithms.length} algorithm{m.algorithms.length === 1 ? "" : "s"}
          {m.modalities.length ? ` · ${m.modalities.join(", ")}` : ""}
        </span>
        {m.requires_human_approval ? <span className="rounded bg-violet-100 px-1.5 py-0.5 font-medium text-violet-900">needs human approval</span> : null}
      </div>
      <div className="mt-2 flex gap-3 text-xs">
        <Link href={`/modules/${m.id}`} className="text-teal-800 underline">
          Details
        </Link>
        {st.runnable ? (
          <Link href={`/discovery?module=${m.id}`} className="text-teal-800 underline">
            Run in Discovery Lab
          </Link>
        ) : (
          <span className="text-slate-500">Cannot be run ({st.label.toLowerCase()})</span>
        )}
      </div>
    </li>
  );
}

export default function ModulesPage() {
  const mods = useApi(() => api.modules(), []);
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const items = (mods.data?.items ?? []).filter(
    (m) => (!status || m.status === status) && (!q || `${m.name} ${m.id} ${m.description}`.toLowerCase().includes(q.toLowerCase())),
  );
  const groups = new Map<string, { title: string; items: ModuleDescriptor[] }>();
  for (const m of items) {
    const g = groups.get(m.category) ?? { title: m.category_title ?? titleCase(m.category), items: [] };
    g.items.push(m);
    groups.set(m.category, g);
  }
  const summary = mods.data?.summary ?? {};

  return (
    <>
      <PageHeader
        title="Methods (discovery modules)"
        description={
          mods.data
            ? `${mods.data.items.length} discovery modules. Status is reported by the backend and never inflated: ${MODULE_STATUS_ORDER.filter((k) => summary[k]).map((k) => `${summary[k]} ${k}`).join(", ")}.`
            : "Discovery module catalogue."
        }
      />
      <div className="mb-4">
        <ModuleStatusLegend />
      </div>
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <div>
          <label htmlFor="mod-status" className={labelCls}>Status</label>
          <select id="mod-status" className={inputCls} value={status} onChange={(e) => setStatus(e.target.value)}>
            <option value="">all</option>
            {MODULE_STATUS_ORDER.map((s) => (
              <option key={s} value={s}>
                {s} ({summary[s] ?? 0})
              </option>
            ))}
          </select>
        </div>
        <div className="min-w-64">
          <label htmlFor="mod-q" className={labelCls}>Search</label>
          <input id="mod-q" className={inputCls} value={q} onChange={(e) => setQ(e.target.value)} placeholder="name or description" />
        </div>
      </div>
      {mods.loading ? <Loading /> : null}
      <ErrorBox error={mods.error} />
      {mods.data && items.length === 0 ? <p className="text-sm text-slate-600">No module matches the filter.</p> : null}
      <div className="space-y-8">
        {[...groups.entries()].map(([cat, g]) => (
          <section key={cat} aria-labelledby={`cat-${cat}`}>
            <h2 id={`cat-${cat}`} className="mb-3 text-base font-semibold text-slate-900">
              {g.title} <span className="text-sm font-normal text-slate-500">({g.items.length})</span>
            </h2>
            <ul className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {g.items.map((m) => (
                <ModuleTile key={m.id} m={m} />
              ))}
            </ul>
          </section>
        ))}
      </div>
    </>
  );
}
