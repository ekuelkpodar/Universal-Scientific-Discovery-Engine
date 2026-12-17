"use client";

import Link from "next/link";
import { api, countItems } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { MODULE_STATUS, MODULE_STATUS_ORDER, epistemicStyle } from "@/lib/status";
import { Card, EmptyState, ErrorBox, Loading, ModuleStatusBadge, KeyValue } from "@/components/ui";
import { DemoLoader } from "@/components/DemoLoader";
import { RunsTable } from "@/components/RunsTable";
import { ExampleCard } from "@/components/ExampleRunner";
import { Icon } from "@/components/icons";
import { GUIDED_EXAMPLES } from "@/lib/examples";

const STEPS = [
  { n: 1, title: "Bring data", text: "Load a bundled demo or upload a CSV, Parquet or JSON table.", icon: "database" },
  { n: 2, title: "Ask a question", text: "Pick a method: equation discovery, causal search, anomaly detection and more.", icon: "flask" },
  { n: 3, title: "Read the verdict", text: "Every finding comes with its evidence, a strength label and its limitations.", icon: "badge" },
] as const;

const LADDER = ["proposed", "observed", "statistically_supported", "model_supported", "independently_validated"] as const;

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

export default function HomePage() {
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
      <section className="relative mb-8 overflow-hidden rounded-2xl bg-gradient-to-br from-slate-900 via-slate-900 to-teal-900 px-6 py-8 text-white shadow-lg sm:px-10 sm:py-10">
        <div aria-hidden="true" className="pointer-events-none absolute -right-16 -top-16 h-64 w-64 rounded-full bg-teal-500/20 blur-3xl" />
        <p className="text-xs font-semibold uppercase tracking-widest text-teal-300">Universal Scientific Discovery Engine</p>
        <h1 className="mt-2 max-w-3xl text-3xl font-semibold tracking-tight sm:text-4xl">Find the equations, causes and patterns hiding in your data.</h1>
        <p className="mt-3 max-w-2xl text-base text-slate-300">
          USDE runs established discovery methods on a dataset and tells you, in plain language, what it found and how much to trust it. Weak results are
          reported as weak; nothing is dressed up as a law.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <a href="#examples" className="inline-flex items-center gap-2 rounded-md bg-teal-500 px-4 py-2 text-sm font-semibold text-slate-950 shadow hover:bg-teal-400">
            <Icon.play className="h-4 w-4" /> Try an example
          </a>
          <Link href="/discovery" className="inline-flex items-center gap-2 rounded-md border border-white/25 px-4 py-2 text-sm font-semibold text-white hover:bg-white/10">
            Use your own data <Icon.arrowRight className="h-4 w-4" />
          </Link>
        </div>
      </section>
      {status.error ? <ErrorBox error={status.error} title="Cannot load system status" /> : null}

      <section aria-labelledby="how-h" className="mb-8">
        <h2 id="how-h" className="sr-only">How it works</h2>
        <ol className="grid gap-3 md:grid-cols-3">
          {STEPS.map((st) => {
            const I = Icon[st.icon];
            return (
              <li key={st.n} className="flex gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-teal-50 text-teal-800">
                  <I className="h-5 w-5" />
                </span>
                <div>
                  <p className="text-sm font-semibold text-slate-900">
                    <span className="text-teal-700">{st.n}.</span> {st.title}
                  </p>
                  <p className="mt-0.5 text-sm text-slate-600">{st.text}</p>
                </div>
              </li>
            );
          })}
        </ol>
      </section>

      <section id="examples" aria-labelledby="examples-h" className="mb-8 scroll-mt-6">
        <h2 id="examples-h" className="text-lg font-semibold text-slate-900">Try it in one click</h2>
        <p className="mb-3 text-sm text-slate-600">Each example loads a bundled dataset, runs a real discovery and opens the result. Nothing is pre-computed.</p>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {GUIDED_EXAMPLES.map((ex) => (
            <ExampleCard key={ex.id} example={ex} />
          ))}
        </div>
      </section>

      <section aria-labelledby="ladder-h" className="mb-8 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 id="ladder-h" className="text-lg font-semibold text-slate-900">How much should you trust a finding?</h2>
        <p className="mt-1 max-w-3xl text-sm text-slate-600">
          Every claim carries a strength label. It only moves up when a check that could have failed did not fail. Contradicted, falsified and
          unresolved labels are shown just as prominently.
        </p>
        <ol className="mt-4 grid gap-2 sm:grid-cols-5">
          {LADDER.map((k, i) => {
            const st = epistemicStyle(k);
            return (
              <li key={k} className="rounded-lg border border-slate-200 p-3">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: st.color }} aria-hidden="true" />
                  <span className="text-xs font-medium text-slate-500">Level {i + 1}</span>
                </div>
                <p className="mt-1 text-sm font-semibold text-slate-900">{st.label}</p>
                <p className="mt-1 text-xs text-slate-600">{st.explanation}</p>
              </li>
            );
          })}
        </ol>
      </section>

      <h2 className="mb-3 text-lg font-semibold text-slate-900">Your workspace</h2>
      {noRuns ? (
        <div className="mb-4">
          <Card title="More demo datasets" id="getting-started">
            <p className="mb-3 text-sm text-slate-700">
              {noData ? "No datasets yet. " : ""}Load any bundled dataset, then open it in the{" "}
              <Link href="/discovery" className="text-teal-800 underline">
                Discovery Lab
              </Link>{" "}
              or{" "}
              <Link href="/datasets" className="text-teal-800 underline">
                upload your own
              </Link>
              .
            </p>
            <DemoLoader onLoaded={() => counts.reload()} />
          </Card>
        </div>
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
