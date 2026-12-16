"use client";

import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { EmptyState, ErrorBox, Loading, PageHeader, EpistemicBadge } from "@/components/ui";
import { EpistemicLegend } from "@/components/legends";
import { ClaimsTabs } from "@/components/ClaimsTabs";
import { StatusFilter } from "@/components/StatusFilter";

export default function HypothesesPage() {
  const hyps = useApi(() => api.hypotheses(500), []);
  const [status, setStatus] = useState("");
  const all = hyps.data?.items ?? [];
  const counts: Record<string, number> = {};
  for (const h of all) counts[h.status] = (counts[h.status] ?? 0) + 1;
  const items = all.filter((h) => !status || h.status === status);

  return (
    <>
      <PageHeader title="Claims & Hypotheses" description="Hypotheses are testable proposals derived from claims; each lists predicted outcomes, falsification criteria and a suggested test." />
      <ClaimsTabs active="hypotheses" />
      <div className="mb-4">
        <EpistemicLegend compact />
      </div>
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <StatusFilter id="hyp-status" value={status} onChange={setStatus} counts={counts} />
        {hyps.data ? <p className="pb-2 text-sm text-slate-600">{items.length} of {all.length} hypotheses</p> : null}
      </div>
      {hyps.loading ? (
        <Loading />
      ) : hyps.error ? (
        <ErrorBox error={hyps.error} />
      ) : all.length === 0 ? (
        <EmptyState title="No hypotheses yet.">
          Run the <Link href="/discovery?module=hypothesis_generation" className="text-teal-800 underline">Hypothesis Generation</Link> module (or a workflow that includes it) after other runs have produced claims.
        </EmptyState>
      ) : items.length === 0 ? (
        <EmptyState title="No hypothesis matches this filter." />
      ) : (
        <ul className="space-y-2">
          {items.map((h) => (
            <li key={h.id} className="rounded-lg border border-slate-200 bg-white p-3 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="min-w-0 flex-1">
                  <Link href={`/hypotheses/${h.id}`} className="font-medium text-slate-900 hover:underline">
                    {h.statement}
                  </Link>
                  <p className="mt-0.5 text-xs text-slate-600">
                    source {h.source} · {h.predicted_outcomes.length} predicted outcomes · {h.falsification_criteria.length} falsification criteria ·{" "}
                    <span className="font-mono">{h.id}</span>
                  </p>
                </div>
                <EpistemicBadge status={h.status} />
              </div>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
