"use client";

import Link from "next/link";
import { api, countItems } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { MODULE_STATUS, MODULE_STATUS_ORDER } from "@/lib/status";
import { Card, EmptyState, ErrorBox, Loading, ModuleStatusBadge, PageHeader, KeyValue } from "@/components/ui";
import { DemoLoader } from "@/components/DemoLoader";
import { RunsTable } from "@/components/RunsTable";

function Count({ label, href, value }: { label: string; href: string; value: { n: number; capped: boolean } | undefined }) {
  return (
    <Link href={href} className="block rounded-lg border border-slate-200 bg-white p-4 shadow-sm hover:border-teal-600">
      <p className="text-xs font-medium uppercase tracking-wide text-slate-600">{label}</p>
      <p className="mt-1 text-3xl font-semibold tabular-nums text-slate-900">
        {value ? `${value.n}${value.capped ? "+" : ""}` : "…"}
      </p>
    </Link>
  );
}

export default function DashboardPage() {
  const status = useApi(() => api.systemStatus(), []);
  const counts = useApi(
    async () => {
      const [datasets, runs, claims, hypotheses] = await Promise.all([countItems("/datasets"), countItems("/runs"), countItems("/claims"), countItems("/hypotheses")]);
      return { datasets, runs, claims, hypotheses };
    },
    [],
  );
  const recent = useApi(() => api.runs({ limit: 8 }), []);
  const s = status.data;
  const noData = counts.data && counts.data.datasets.n === 0;
  const noRuns = counts.data && counts.data.runs.n === 0;

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Live state of this USDE installation. Every number on this page is read from the API; nothing is estimated or pre-filled."
      />
      {status.error ? <ErrorBox error={status.error} title="Cannot load system status" /> : null}

      {noRuns ? (
        <Card title="Getting started" className="mb-6 border-teal-300" id="getting-started">
          <p className="mb-3 text-sm text-slate-700">
            {noData ? "No datasets exist yet, so there are no runs, claims or hypotheses either. " : "No discovery run has been made yet. "}
            Load a demo dataset below (or{" "}
            <Link href="/datasets" className="text-teal-800 underline">
              upload your own
            </Link>
            ), then open the{" "}
            <Link href="/discovery" className="text-teal-800 underline">
              Discovery Lab
            </Link>{" "}
            to run a module on it.
          </p>
          <DemoLoader onLoaded={() => counts.reload()} />
        </Card>
      ) : null}

      <section aria-label="Counts" className="mb-6 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Count label="Datasets" href="/datasets" value={counts.data?.datasets} />
        <Count label="Runs" href="/runs" value={counts.data?.runs} />
        <Count label="Claims" href="/claims" value={counts.data?.claims} />
        <Count label="Hypotheses" href="/hypotheses" value={counts.data?.hypotheses} />
      </section>
      {counts.error ? <ErrorBox error={counts.error} /> : null}

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Recent runs" className="lg:col-span-2" id="recent-runs" actions={<Link href="/runs" className="text-sm text-teal-800 underline">All runs</Link>}>
          {recent.loading ? (
            <Loading />
          ) : recent.error ? (
            <ErrorBox error={recent.error} />
          ) : recent.data && recent.data.items.length ? (
            <RunsTable runs={recent.data.items} caption="Most recent discovery runs" />
          ) : (
            <EmptyState title="No runs yet.">
              Open the <Link href="/discovery" className="text-teal-800 underline">Discovery Lab</Link> to run a module on a dataset.
            </EmptyState>
          )}
        </Card>

        <div className="space-y-6">
          <Card title="Module status" id="module-status" actions={<Link href="/modules" className="text-sm text-teal-800 underline">Catalogue</Link>}>
            {s ? (
              <>
                <ul className="space-y-2">
                  {MODULE_STATUS_ORDER.filter((k) => (s.modules[k] ?? 0) > 0 || k !== "unavailable").map((k) => (
                    <li key={k} className="flex items-center justify-between gap-2 text-sm">
                      <span className="flex items-center gap-2">
                        <ModuleStatusBadge status={k} />
                      </span>
                      <span className="font-mono tabular-nums text-slate-900">{s.modules[k] ?? 0}</span>
                    </li>
                  ))}
                </ul>
                <p className="mt-3 text-xs text-slate-600">
                  {MODULE_STATUS.planned.label} and {MODULE_STATUS.unavailable.label.toLowerCase()} modules cannot be run. Total:{" "}
                  {Object.values(s.modules).reduce((a, b) => a + (b ?? 0), 0)} modules.
                </p>
              </>
            ) : status.loading ? (
              <Loading />
            ) : null}
          </Card>

          <Card title="System" id="system">
            {s ? (
              <KeyValue
                items={[
                  ["Version", s.version],
                  ["Source", <span key="s" className="font-mono text-xs">{s.source_version ? s.source_version.slice(0, 12) : "unknown"}</span>],
                  ["Database", s.database],
                  ["Authentication", s.auth_required ? "required (bearer token)" : "off (local mode)"],
                  ["Python", String(s.environment.python ?? "—")],
                  ["CPUs", String(s.environment.cpu_count ?? "—")],
                  ["UNDE", s.integrations.unde.available ? "available" : "not configured"],
                  ["External LLM", s.integrations.llm.available ? `available (${s.integrations.llm.provider})` : "not enabled"],
                  ["Literature search", s.integrations.literature.enabled ? "enabled" : "disabled"],
                ]}
              />
            ) : status.loading ? (
              <Loading />
            ) : null}
          </Card>
        </div>
      </div>
    </>
  );
}
