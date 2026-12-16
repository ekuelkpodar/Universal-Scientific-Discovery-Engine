"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { api, downloadFile } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { epistemicStyle } from "@/lib/status";
import type { KgNode } from "@/lib/types";
import { NetworkGraph, type NetEdge, type NetNode } from "@/components/charts/NetworkGraph";
import { btn, Card, EmptyState, EpistemicBadge, ErrorBox, JsonView, Loading, PageHeader, Tag } from "@/components/ui";
import { EpistemicLegend } from "@/components/legends";

/** Fixed colour per node role (never by rank). Claim-like nodes share one colour and carry their epistemic status as a ring. */
const ROLE_COLORS: Record<string, string> = {
  Dataset: "#257de0",
  DiscoveryRun: "#f47230",
  claim: "#00b894",
  Evidence: "#f2a600",
  assumption: "#ee7fac",
  Hypothesis: "#6a4ce2",
  other: "#94a3b8",
};

function role(n: KgNode): string {
  if (n.type in ROLE_COLORS && n.type !== "claim" && n.type !== "other") return n.type;
  if (n.status) return "claim";
  return "other";
}

function hrefFor(n: KgNode): string | null {
  if (n.id.startsWith("run_")) return `/runs/${n.id}`;
  if (n.id.startsWith("ds_")) return `/datasets/${n.id}`;
  if (n.id.startsWith("claim_")) return `/claims/${n.id}`;
  if (n.id.startsWith("hyp_")) return `/hypotheses/${n.id}`;
  return null;
}

export default function KnowledgeGraphPage() {
  const kg = useApi(() => api.knowledgeGraph(2000), []);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<string | null>(null);
  const [dlError, setDlError] = useState<unknown>(null);

  const nodes = useMemo(() => kg.data?.nodes ?? [], [kg.data]);
  const edges = useMemo(() => kg.data?.edges ?? [], [kg.data]);
  const roleCounts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const n of nodes) c[role(n)] = (c[role(n)] ?? 0) + 1;
    return c;
  }, [nodes]);
  const byId = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);

  const view = useMemo(() => {
    const vis = nodes.filter((n) => !hidden.has(role(n)));
    const ids = new Set(vis.map((n) => n.id));
    const netNodes: NetNode[] = vis.map((n) => ({
      id: n.id,
      label: n.label || n.id,
      color: ROLE_COLORS[role(n)],
      ring: n.status ? epistemicStyle(n.status).color : undefined,
      radius: role(n) === "claim" ? 8 : role(n) === "assumption" || role(n) === "Evidence" ? 5 : 7,
    }));
    const netEdges: NetEdge[] = edges
      .filter((e) => ids.has(e.source) && ids.has(e.target))
      .map((e) => ({ source: e.source, target: e.target, directed: true, label: e.relation, color: e.relation === "CONTRADICTS" ? "#c2410c" : undefined }));
    return { netNodes, netEdges };
  }, [nodes, edges, hidden]);

  const sel = selected ? byId.get(selected) : undefined;
  const selEdges = selected ? edges.filter((e) => e.source === selected || e.target === selected) : [];

  return (
    <>
      <PageHeader
        title="Knowledge Graph"
        description="Datasets, runs, claims, evidence and assumptions as recorded by the platform (W3C PROV-style relations). Click or press Enter on a node for details."
        actions={
          <button
            type="button"
            className={btn.secondary}
            onClick={async () => {
              setDlError(null);
              try {
                await downloadFile("/knowledge-graph/prov", "usde-prov.jsonld");
              } catch (e) {
                setDlError(e);
              }
            }}
          >
            Download PROV JSON-LD
          </button>
        }
      />
      <ErrorBox error={dlError} title="Download failed" />
      {kg.loading ? (
        <Loading />
      ) : kg.error ? (
        <ErrorBox error={kg.error} />
      ) : nodes.length === 0 ? (
        <EmptyState title="The knowledge graph is empty.">
          It fills as runs produce claims. <Link href="/datasets" className="text-teal-800 underline">Load a demo dataset</Link> and run a module in the{" "}
          <Link href="/discovery" className="text-teal-800 underline">Discovery Lab</Link>.
        </EmptyState>
      ) : (
        <div className="grid gap-6 xl:grid-cols-3">
          <Card title={`Graph (${view.netNodes.length} of ${nodes.length} nodes, ${view.netEdges.length} edges)`} className="xl:col-span-2" id="kg-graph">
            <fieldset className="mb-3">
              <legend className="mb-1 text-sm font-medium text-slate-800">Node types (uncheck to hide)</legend>
              <div className="flex flex-wrap gap-x-4 gap-y-1">
                {Object.keys(ROLE_COLORS)
                  .filter((r) => roleCounts[r])
                  .map((r) => (
                    <label key={r} htmlFor={`kg-type-${r}`} className="inline-flex items-center gap-1.5 text-sm text-slate-800">
                      <input
                        id={`kg-type-${r}`}
                        type="checkbox"
                        className="h-4 w-4 accent-teal-700"
                        checked={!hidden.has(r)}
                        onChange={(e) => {
                          const next = new Set(hidden);
                          if (e.target.checked) next.delete(r);
                          else next.add(r);
                          setHidden(next);
                        }}
                      />
                      <span aria-hidden="true" className="inline-block h-3 w-3 rounded-full" style={{ background: ROLE_COLORS[r] }} />
                      {r === "claim" ? "claims (ring = epistemic status)" : r} ({roleCounts[r]})
                    </label>
                  ))}
              </div>
            </fieldset>
            <NetworkGraph nodes={view.netNodes} edges={view.netEdges} height={560} selectedId={selected} onSelect={setSelected} ariaLabel="Knowledge graph" showLabels={false} />
            <p className="mt-2 text-xs text-slate-600">Arrows point from subject to object (e.g. claim → run for WAS_GENERATED_BY, evidence → claim for SUPPORTS). Hover a node for its label.</p>
          </Card>
          <div className="space-y-6">
            <Card title="Selected node" id="kg-detail">
              {sel ? (
                <div className="space-y-3 text-sm">
                  <div className="flex flex-wrap items-center gap-2">
                    <Tag>{sel.type}</Tag>
                    {sel.status ? <EpistemicBadge status={sel.status} /> : null}
                  </div>
                  <p className="text-slate-900">{sel.label}</p>
                  <p className="break-all font-mono text-xs text-slate-600">{sel.id}</p>
                  {hrefFor(sel) ? (
                    <Link href={hrefFor(sel)!} className="text-teal-800 underline">
                      Open {sel.type}
                    </Link>
                  ) : null}
                  <div>
                    <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-600">Relations ({selEdges.length})</h3>
                    <ul className="max-h-80 space-y-1 overflow-y-auto">
                      {selEdges.map((e, i) => {
                        const other = e.source === sel.id ? e.target : e.source;
                        const on = byId.get(other);
                        return (
                          <li key={i} className="rounded bg-slate-50 px-2 py-1">
                            <span className="font-mono text-xs text-slate-600">{e.source === sel.id ? `→ ${e.relation}` : `← ${e.relation}`}</span>{" "}
                            <button type="button" className="text-left text-teal-800 underline" onClick={() => setSelected(other)}>
                              {on?.label || other}
                            </button>
                            {Object.keys(e.properties ?? {}).length ? <span className="block text-xs text-slate-600">{Object.entries(e.properties).map(([k, v]) => `${k}: ${String(v)}`).join(" · ")}</span> : null}
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                  <details>
                    <summary className="cursor-pointer text-xs text-slate-600">Node JSON</summary>
                    <JsonView value={sel} maxHeight="12rem" />
                  </details>
                </div>
              ) : (
                <p className="text-sm text-slate-600">Select a node in the graph.</p>
              )}
            </Card>
            <EpistemicLegend compact />
          </div>
        </div>
      )}
    </>
  );
}
