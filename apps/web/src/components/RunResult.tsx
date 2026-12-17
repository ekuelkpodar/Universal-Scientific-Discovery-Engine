import Link from "next/link";
import type { DiscoveryResult } from "@/lib/types";
import { fmtDate } from "@/lib/format";
import { ClaimCard } from "./ClaimCard";
import { VizGrid } from "./charts/VizRenderer";
import { Card, Collapsible, EmptyState, JsonView, MetricsTable, Notice, RunStatusBadge } from "./ui";
import { RUN_STATUS } from "@/lib/status";
import { Verdict } from "./Verdict";

export function RunResult({ result }: { result: DiscoveryResult }) {
  const claims = result.claims ?? [];
  return (
    <div className="space-y-5">
      <Verdict result={result} />

      <Card title="Run details" id="result-summary">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <RunStatusBadge status={result.status} />
          <span className="text-slate-600">
            {result.module_id} · {result.algorithm} v{result.algorithm_version}
          </span>
          {result.finished_at ? <span className="text-slate-600">finished {fmtDate(result.finished_at)}</span> : null}
          <Link href={`/runs/${result.run_id}`} className="font-mono text-xs text-teal-800 underline">
            {result.run_id}
          </Link>
        </div>
        <p className="mt-2 text-slate-900">{result.summary || <span className="italic text-slate-600">No summary was produced.</span>}</p>
        {result.status === "inconclusive" ? (
          <div className="mt-3">
            <Notice tone="warning" title="Inconclusive">
              {RUN_STATUS.inconclusive.explanation} An inconclusive result is a valid scientific outcome, not a failure.
            </Notice>
          </div>
        ) : null}
        {result.error ? (
          <div className="mt-3 rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-900" role="alert">
            <p className="font-semibold">Run error</p>
            <p className="mt-1 whitespace-pre-wrap">{result.error}</p>
          </div>
        ) : null}
      </Card>

      {result.warnings?.length || result.safeguards?.length ? (
        <Card title={`Warnings and safeguards (${(result.warnings?.length ?? 0) + (result.safeguards?.length ?? 0)})`} id="result-warnings">
          {result.warnings?.length ? (
            <ul className="list-disc space-y-1 pl-5 text-sm text-amber-950">
              {result.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          ) : null}
          {result.safeguards?.length ? (
            <div className="mt-2">
              <p className="mb-1 text-sm font-medium text-slate-800">Triggered scientific safeguards</p>
              <JsonView value={result.safeguards} maxHeight="14rem" />
            </div>
          ) : null}
        </Card>
      ) : null}

      <section aria-labelledby="claims-h">
        <h2 id="claims-h" className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-700">
          Claims and their evidence ({claims.length})
        </h2>
        {claims.length ? (
          <div className="space-y-3">
            {claims.map((c, i) => (
              <ClaimCard key={c.id} claim={c} defaultOpen={i === 0 && claims.length <= 2} />
            ))}
          </div>
        ) : (
          <EmptyState title="This run produced no claims.">
            {result.status === "failed" ? "The run failed before any claim could be assessed." : "No claim met the module's evidence requirements."}
          </EmptyState>
        )}
      </section>

      <Card title="Charts" id="result-charts">
        <VizGrid specs={result.visualizations ?? []} />
      </Card>

      <Collapsible summary="All metrics">
        <MetricsTable metrics={result.metrics ?? {}} />
      </Collapsible>

      {result.uncertainty?.length ? (
        <Card title="Run-level uncertainty" id="result-uncertainty">
          <JsonView value={result.uncertainty} maxHeight="16rem" />
        </Card>
      ) : null}

      <Collapsible summary="Provenance (dataset hash, configuration, seed, package versions)">
        <JsonView value={result.provenance} />
      </Collapsible>
      {result.artifacts?.length ? (
        <Collapsible summary={`Artifacts (${result.artifacts.length})`}>
          <JsonView value={result.artifacts} />
        </Collapsible>
      ) : null}
    </div>
  );
}
