"use client";

import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { humanize } from "@/lib/format";
import { EmptyState, ErrorBox, inputCls, labelCls, Loading, PageHeader, EpistemicBadge } from "@/components/ui";
import { EpistemicLegend } from "@/components/legends";
import { ClaimsTabs } from "@/components/ClaimsTabs";
import { StatusFilter } from "@/components/StatusFilter";

export default function ClaimsPage() {
  const claims = useApi(() => api.claims(500), []);
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const all = claims.data?.items ?? [];
  const counts: Record<string, number> = {};
  for (const c of all) counts[c.epistemic_status] = (counts[c.epistemic_status] ?? 0) + 1;
  const items = all.filter((c) => (!status || c.epistemic_status === status) && (!q || c.statement.toLowerCase().includes(q.toLowerCase())));

  return (
    <>
      <PageHeader title="Claims & Hypotheses" description="Claims are produced by discovery runs; none of them is presented as established fact. Open a claim to see its evidence chain and to change its status." />
      <ClaimsTabs active="claims" />
      <div className="mb-4">
        <EpistemicLegend compact />
      </div>
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <StatusFilter id="claims-status" value={status} onChange={setStatus} counts={counts} />
        <div className="min-w-64">
          <label htmlFor="claims-q" className={labelCls}>Search statements</label>
          <input id="claims-q" className={inputCls} value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        {claims.data ? (
          <p className="pb-2 text-sm text-slate-600">
            {items.length} of {all.length}
            {all.length >= 500 ? "+ (first 500 loaded)" : ""} claims
          </p>
        ) : null}
      </div>
      {claims.loading ? (
        <Loading />
      ) : claims.error ? (
        <ErrorBox error={claims.error} />
      ) : all.length === 0 ? (
        <EmptyState title="No claims yet.">
          Claims appear after a run in the <Link href="/discovery" className="text-teal-800 underline">Discovery Lab</Link> finds something that meets its evidence requirements.
        </EmptyState>
      ) : items.length === 0 ? (
        <EmptyState title="No claim matches these filters." />
      ) : (
        <ul className="space-y-2">
          {items.map((c) => (
            <li key={c.id} className="rounded-lg border border-slate-200 bg-white p-3 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="min-w-0 flex-1">
                  <Link href={`/claims/${c.id}`} className="font-medium text-slate-900 hover:underline">
                    {c.statement}
                  </Link>
                  <p className="mt-0.5 text-xs text-slate-600">
                    {humanize(c.claim_type)} · {c.assumptions.length} assumptions · {c.supporting_evidence.length} supporting / {c.contradictory_evidence.length} contradictory evidence ·{" "}
                    {c.limitations.length} limitations · <span className="font-mono">{c.id}</span>
                  </p>
                </div>
                <EpistemicBadge status={c.epistemic_status} />
              </div>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
