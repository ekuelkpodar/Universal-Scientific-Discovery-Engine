"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { fmtDate } from "@/lib/format";
import { Card, EpistemicBadge, ErrorBox, JsonView, KeyValue, List, Loading, PageHeader } from "@/components/ui";
import { StatusChangeForm } from "@/components/StatusChangeForm";
import { epistemicStyle } from "@/lib/status";

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-600">{title}</h3>
      {children}
    </div>
  );
}

export default function HypothesisDetailPage() {
  const { id } = useParams<{ id: string }>();
  const hyp = useApi(() => api.hypothesis(id), [id]);
  const h = hyp.data;
  if (hyp.loading && !h) return <Loading />;
  if (hyp.error || !h) return <ErrorBox error={hyp.error ?? "not found"} />;
  const test = h.test as Record<string, string> | null;

  return (
    <>
      <PageHeader title="Hypothesis" description={<span className="font-mono text-xs">{h.id}</span>} />
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <Card title="Statement" id="hyp-statement">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Testable proposal · source {h.source}</p>
            <p className="mt-1 text-lg text-slate-900">{h.statement}</p>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <EpistemicBadge status={h.status} />
              <span className="text-sm text-slate-600">{epistemicStyle(h.status).explanation}</span>
            </div>
          </Card>
          <Card title="Content" id="hyp-content">
            <div className="grid gap-4 md:grid-cols-2">
              <Section title="Predicted outcomes"><List items={h.predicted_outcomes} /></Section>
              <Section title="Falsification criteria"><List items={h.falsification_criteria} /></Section>
              <Section title="Assumptions"><List items={h.assumptions} /></Section>
              <Section title="Suggested experiments"><List items={h.suggested_experiments} /></Section>
              <Section title="Proposed mechanism">
                <p className="text-sm text-slate-800">{h.proposed_mechanism || <span className="italic text-slate-600">None proposed.</span>}</p>
              </Section>
              <Section title="Uncertainty">
                <p className="text-sm text-slate-800">{h.uncertainty || <span className="italic text-slate-600">Not stated.</span>}</p>
              </Section>
              <Section title="Associated observations">
                <ul className="space-y-0.5 text-sm">
                  {h.associated_observations.map((o) => (
                    <li key={o}>
                      <Link href={o.startsWith("run_") ? `/runs/${o}` : o.startsWith("claim_") ? `/claims/${o}` : "#"} className="font-mono text-xs text-teal-800 underline">
                        {o}
                      </Link>
                    </li>
                  ))}
                </ul>
              </Section>
              <Section title="Suggested test">
                {test ? (
                  <KeyValue
                    items={Object.entries(test).map(([k, v]) => [
                      k,
                      k === "dataset_id" ? <Link key={k} href={`/datasets/${v}`} className="font-mono text-xs underline">{String(v)}</Link> : k === "module" ? <Link key={k} href={`/discovery?module=${v}${test.dataset_id ? `&dataset=${test.dataset_id}` : ""}`} className="underline">{String(v)}</Link> : String(v),
                    ])}
                  />
                ) : (
                  <p className="text-sm italic text-slate-600">None.</p>
                )}
              </Section>
            </div>
          </Card>
          <Card title="Evidence" id="hyp-evidence">
            <div className="grid gap-4 md:grid-cols-2">
              <Section title={`Supporting (${h.supporting_evidence.length})`}>
                {h.supporting_evidence.length ? <JsonView value={h.supporting_evidence} maxHeight="14rem" /> : <p className="text-sm italic text-slate-600">None recorded.</p>}
              </Section>
              <Section title={`Contradictory (${h.contradictory_evidence.length})`}>
                {h.contradictory_evidence.length ? <JsonView value={h.contradictory_evidence} maxHeight="14rem" /> : <p className="text-sm italic text-slate-600">None recorded.</p>}
              </Section>
            </div>
          </Card>
        </div>
        <div className="space-y-6">
          <Card title="Change status" id="hyp-status-card">
            <StatusChangeForm
              idPrefix="hyp"
              withSupports
              current={h.status}
              onSubmit={async (b) => {
                await api.setHypothesisStatus(h.id, b);
                hyp.reload();
              }}
            />
          </Card>
          <Card title="Status history" id="hyp-history">
            <ol className="space-y-2 text-sm">
              {h.status_history.map((s, i) => (
                <li key={i} className="border-l-2 border-slate-200 pl-3">
                  <EpistemicBadge status={s.status} />
                  <p className="mt-0.5 text-slate-800">{s.reason}</p>
                  <p className="text-xs text-slate-500">{fmtDate(s.at)}{s.evidence_run_id ? ` · evidence ${s.evidence_run_id}` : ""}</p>
                </li>
              ))}
            </ol>
          </Card>
        </div>
      </div>
    </>
  );
}
