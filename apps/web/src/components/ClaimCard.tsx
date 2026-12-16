import Link from "next/link";
import type { Claim, Evidence } from "@/lib/types";
import { fmtNumber, humanize } from "@/lib/format";
import { EpistemicBadge, List, Tag, ValueCell } from "./ui";

export function EvidenceList({ items, kind }: { items: Evidence[]; kind: "supporting" | "contradictory" }) {
  if (!items.length) return <p className="text-sm italic text-slate-600">No {kind} evidence recorded.</p>;
  return (
    <ul className="space-y-2">
      {items.map((e) => (
        <li key={e.id} className={`rounded border-l-4 bg-slate-50 px-3 py-2 text-sm ${e.supports ? "border-emerald-500" : "border-orange-500"}`}>
          <div className="flex flex-wrap items-center gap-2">
            <Tag>{e.kind}</Tag>
            <span className="text-xs font-medium text-slate-700">{e.supports ? "supports" : "contradicts"}</span>
            {e.source_run_id ? (
              <Link href={`/runs/${e.source_run_id}`} className="font-mono text-xs text-teal-800 underline">
                {e.source_run_id}
              </Link>
            ) : null}
          </div>
          <p className="mt-1 text-slate-800">{e.description}</p>
          {Object.keys(e.statistic ?? {}).length ? (
            <div className="mt-1 text-xs text-slate-700">
              <ValueCell value={e.statistic} />
            </div>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

function ValidityDomain({ value }: { value: Record<string, unknown> }) {
  const entries = Object.entries(value ?? {});
  if (!entries.length) return <p className="text-sm italic text-slate-600">Not stated by the module. Treat the claim as valid only for data like the analysed dataset.</p>;
  return (
    <ul className="text-sm text-slate-800">
      {entries.map(([k, v]) => (
        <li key={k}>
          <span className="font-mono text-xs text-slate-600">{k}</span>: <ValueCell value={v} />
        </li>
      ))}
    </ul>
  );
}

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-600">{title}</h4>
      {children}
    </div>
  );
}

export function ClaimBody({ claim }: { claim: Claim }) {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Block title="Assumptions">
        <List items={claim.assumptions} empty="No assumptions stated by the module." />
      </Block>
      <Block title="Limitations">
        <List items={claim.limitations} empty="No limitations stated by the module." />
      </Block>
      <Block title="Supporting evidence">
        <EvidenceList items={claim.supporting_evidence ?? []} kind="supporting" />
      </Block>
      <Block title="Contradictory evidence">
        <EvidenceList items={claim.contradictory_evidence ?? []} kind="contradictory" />
      </Block>
      <Block title="Validity domain">
        <ValidityDomain value={claim.validity_domain} />
      </Block>
      <Block title="Falsification criteria">
        <List items={claim.falsification_criteria} />
      </Block>
      {claim.alternatives?.length ? (
        <Block title="Alternative explanations">
          <List items={claim.alternatives} />
        </Block>
      ) : null}
      {claim.uncertainty?.length ? (
        <div className="md:col-span-2">
          <Block title="Uncertainty (with method)">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-600">
                  <tr>
                    <th scope="col" className="py-1 pr-3 font-medium">Quantity</th>
                    <th scope="col" className="py-1 pr-3 font-medium">Value</th>
                    <th scope="col" className="py-1 pr-3 font-medium">Interval</th>
                    <th scope="col" className="py-1 pr-3 font-medium">Method</th>
                    <th scope="col" className="py-1 font-medium">Interpretation</th>
                  </tr>
                </thead>
                <tbody>
                  {claim.uncertainty.map((u, i) => (
                    <tr key={i} className="border-t border-slate-100 align-top">
                      <td className="py-1 pr-3">{u.quantity}</td>
                      <td className="py-1 pr-3 font-mono">{fmtNumber(u.value)}</td>
                      <td className="py-1 pr-3 font-mono">
                        {u.lower !== null || u.upper !== null ? `[${fmtNumber(u.lower)}, ${fmtNumber(u.upper)}]${u.level ? ` @ ${u.level}` : ""}` : "—"}
                      </td>
                      <td className="py-1 pr-3">{u.method}</td>
                      <td className="py-1 text-slate-700">{u.interpretation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Block>
        </div>
      ) : null}
    </div>
  );
}

export function ClaimCard({ claim, defaultOpen = false }: { claim: Claim; defaultOpen?: boolean }) {
  return (
    <article className="rounded-lg border border-slate-200 bg-white shadow-sm" aria-label={`Claim: ${claim.statement}`}>
      <div className="flex flex-wrap items-start justify-between gap-3 p-4">
        <div className="min-w-0 flex-1">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Candidate claim · {humanize(claim.claim_type)}</p>
          <p className="mt-1 font-medium text-slate-900">{claim.statement}</p>
          {claim.expression ? (
            <p className="mt-1 overflow-x-auto font-mono text-xs text-slate-700">
              <span className="text-slate-500">expression: </span>
              {claim.expression}
            </p>
          ) : null}
          {claim.variables?.length ? (
            <p className="mt-1 flex flex-wrap gap-1">
              {claim.variables.map((v) => (
                <Tag key={v}>{v}</Tag>
              ))}
            </p>
          ) : null}
        </div>
        <div className="flex flex-col items-end gap-2">
          <EpistemicBadge status={claim.epistemic_status} />
          <Link href={`/claims/${claim.id}`} className="text-xs text-teal-800 underline">
            Claim detail
          </Link>
        </div>
      </div>
      <details className="border-t border-slate-100" open={defaultOpen}>
        <summary className="cursor-pointer px-4 py-2 text-sm text-slate-700 hover:bg-slate-50">
          Assumptions ({claim.assumptions?.length ?? 0}), limitations ({claim.limitations?.length ?? 0}), evidence (
          {claim.supporting_evidence?.length ?? 0} supporting, {claim.contradictory_evidence?.length ?? 0} contradictory), validity domain
        </summary>
        <div className="p-4 pt-2">
          <ClaimBody claim={claim} />
        </div>
      </details>
    </article>
  );
}
