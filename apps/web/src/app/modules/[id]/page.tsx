"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { moduleStatusStyle } from "@/lib/status";
import { btn, Card, Collapsible, ErrorBox, JsonView, KeyValue, List, Loading, ModuleStatusBadge, Notice, PageHeader, Tag } from "@/components/ui";

export default function ModuleDetailPage() {
  const { id } = useParams<{ id: string }>();
  const mod = useApi(() => api.module(id), [id]);
  const m = mod.data;
  if (mod.loading) return <Loading />;
  if (mod.error || !m) return <ErrorBox error={mod.error ?? "not found"} />;
  const st = moduleStatusStyle(m.status);
  return (
    <>
      <PageHeader
        title={`${m.number}. ${m.name}`}
        description={m.description || undefined}
        actions={
          st.runnable ? (
            <Link href={`/discovery?module=${m.id}`} className={btn.primary}>
              Run in Discovery Lab
            </Link>
          ) : (
            <span className="flex flex-col items-end gap-1">
              <button type="button" className={btn.primary} disabled aria-describedby="mod-norun">
                Run in Discovery Lab
              </button>
              <span id="mod-norun" className="text-xs text-slate-600">
                Disabled: module is {st.label.toLowerCase()}.
              </span>
            </span>
          )
        }
      />
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <ModuleStatusBadge status={m.status} />
        <span className="text-sm text-slate-600">{st.explanation}</span>
      </div>
      {m.requires_human_approval ? (
        <div className="mb-4">
          <Notice tone="approval" title="Human approval required">
            Outputs of this module are proposals (interventions or experiments). Acting on them needs explicit human approval; the Discovery Lab asks the user to confirm
            before running it.
          </Notice>
        </div>
      ) : null}
      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Overview" className="lg:col-span-1" id="mod-overview">
          <KeyValue
            items={[
              ["ID", <span key="id" className="font-mono text-xs">{m.id}</span>],
              ["Category", m.category_title ?? m.category],
              ["Modalities", m.modalities.length ? m.modalities.join(", ") : "—"],
              ["Claim types", m.output_claim_types.length ? <span key="c" className="flex flex-wrap gap-1">{m.output_claim_types.map((c) => <Tag key={c}>{c}</Tag>)}</span> : "—"],
              ["Charts", m.visualizations.length ? m.visualizations.join(", ") : "—"],
            ]}
          />
          <h3 className="mb-1 mt-4 text-xs font-semibold uppercase tracking-wide text-slate-600">Validation methodology</h3>
          <p className="text-sm text-slate-800">{m.validation_methodology || <span className="italic text-slate-600">Not documented.</span>}</p>
          <h3 className="mb-1 mt-4 text-xs font-semibold uppercase tracking-wide text-slate-600">Limitations</h3>
          <List items={m.limitations} />
          {Object.keys(m.input_schema).length ? (
            <>
              <h3 className="mb-1 mt-4 text-xs font-semibold uppercase tracking-wide text-slate-600">Inputs</h3>
              <ul className="space-y-0.5 text-sm">
                {Object.entries(m.input_schema).map(([k, v]) => (
                  <li key={k}>
                    <span className="font-mono text-xs">{k}</span>: {typeof v === "string" ? v : JSON.stringify(v)}
                  </li>
                ))}
              </ul>
            </>
          ) : null}
          <h3 className="mb-1 mt-4 text-xs font-semibold uppercase tracking-wide text-slate-600">References</h3>
          <List items={m.references} empty="None listed." />
          <div className="mt-4">
            <Collapsible summary="Resource requirements">
              <JsonView value={m.resources} />
            </Collapsible>
          </div>
        </Card>
        <div className="space-y-4 lg:col-span-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-700">Algorithms ({m.algorithms.length})</h2>
          {m.algorithms.length === 0 ? <p className="text-sm text-slate-600">No executable algorithm exists for this module yet.</p> : null}
          {m.algorithms.map((a) => (
            <Card
              key={a.id}
              id={`algo-${a.id}`}
              title={
                <span className="normal-case tracking-normal">
                  {a.name} <span className="ml-1 font-mono text-xs font-normal text-slate-500">{a.id} v{a.version}</span>
                </span>
              }
              actions={<ModuleStatusBadge status={a.status} />}
            >
              <p className="text-sm text-slate-800">{a.description}</p>
              {a.requires.length ? <p className="mt-1 text-xs text-slate-600">Optional packages: {a.requires.join(", ")}</p> : null}
              <div className="mt-3 grid gap-4 md:grid-cols-2">
                <div>
                  <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-600">Parameters</h3>
                  {Object.keys(a.parameters).length ? (
                    <table className="w-full text-left text-xs">
                      <thead className="text-slate-600">
                        <tr>
                          <th scope="col" className="py-0.5 pr-2 font-medium">Name</th>
                          <th scope="col" className="py-0.5 pr-2 font-medium">Type</th>
                          <th scope="col" className="py-0.5 font-medium">Default</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(a.parameters).map(([k, p]) => (
                          <tr key={k} className="border-t border-slate-100 align-top">
                            <td className="py-0.5 pr-2 font-mono">{k}</td>
                            <td className="py-0.5 pr-2 font-mono text-slate-700">{p.type ?? "—"}</td>
                            <td className="py-0.5 text-slate-700">
                              {"default" in p ? JSON.stringify(p.default) : p.required ? "required" : "—"}
                              {p.description ? <span className="block text-slate-500">{p.description}</span> : null}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <p className="text-sm text-slate-600">None.</p>
                  )}
                </div>
                <div>
                  <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-600">Limitations</h3>
                  <List items={a.limitations} />
                  <h3 className="mb-1 mt-3 text-xs font-semibold uppercase tracking-wide text-slate-600">References</h3>
                  <List items={a.references} empty="None listed." />
                </div>
              </div>
            </Card>
          ))}
        </div>
      </div>
    </>
  );
}
