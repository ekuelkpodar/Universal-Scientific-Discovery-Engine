"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { fmtDate, fmtNumber, fmtPercent } from "@/lib/format";
import type { BenchmarkReport } from "@/lib/types";
import { btn, Card, Collapsible, EmptyState, ErrorBox, inputCls, labelCls, Loading, Notice, PageHeader, RunStatusBadge, Tag, ValueCell } from "@/components/ui";
import { Markdown } from "@/components/Markdown";

function ReportView({ rep }: { rep: BenchmarkReport }) {
  const s = rep.summary;
  return (
    <div className="space-y-3">
      <p className="text-sm text-slate-700">
        <span className="font-mono text-xs">{rep.id}</span> · {fmtDate(rep.created_at)} · seeds {rep.seeds.join(", ")} · {rep.quick ? "quick mode" : "full mode"}
      </p>
      <dl className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-4 lg:grid-cols-7">
        {[
          ["Cells", s.cells],
          ["Passed", s.passed],
          ["Failed", s.failed],
          ["Errors", s.errors],
          ["Skipped", s.skipped],
          ["Recovery rate", fmtPercent(s.recovery_rate)],
          ["Negative-control pass", fmtPercent(s.negative_control_pass_rate)],
        ].map(([k, v]) => (
          <div key={String(k)} className="rounded border border-slate-200 bg-slate-50 p-2">
            <dt className="text-xs text-slate-600">{k}</dt>
            <dd className="font-mono text-base tabular-nums text-slate-900">{typeof v === "number" ? fmtNumber(v) : v}</dd>
          </div>
        ))}
      </dl>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <caption className="sr-only">Benchmark cells</caption>
          <thead>
            <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
              {["Benchmark", "Module", "Seed", "Noise", "Outcome", "Score", "Runtime (s)"].map((h) => (
                <th key={h} scope="col" className="py-1.5 pr-3 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rep.cells.map((c, i) => (
              <tr key={i} className="border-b border-slate-100 align-top">
                <td className="py-1.5 pr-3 font-mono text-xs">
                  {c.benchmark}
                  {c.negative ? <span className="ml-1"><Tag>negative control</Tag></span> : null}
                </td>
                <td className="py-1.5 pr-3 text-slate-700">{c.module}</td>
                <td className="py-1.5 pr-3 font-mono">{c.seed}</td>
                <td className="py-1.5 pr-3 font-mono">{fmtNumber(c.noise)}</td>
                <td className="py-1.5 pr-3">
                  <RunStatusBadge status={c.outcome} />
                </td>
                <td className="max-w-md py-1.5 pr-3 text-xs">
                  <ValueCell value={c.score} />
                </td>
                <td className="py-1.5 font-mono">{fmtNumber(c.runtime_s)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Collapsible summary="Markdown report">
        <Markdown source={rep.markdown} />
      </Collapsible>
    </div>
  );
}

export default function BenchmarksPage() {
  const bm = useApi(() => api.benchmarks(), []);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [seeds, setSeeds] = useState("0");
  const [quick, setQuick] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<BenchmarkReport | null>(null);
  const items = bm.data?.items ?? [];
  const categories = [...new Set(items.map((b) => b.category))];

  async function run() {
    setBusy(true);
    setError(null);
    try {
      const seedList = seeds.split(",").map((s) => Number(s.trim())).filter((n) => Number.isInteger(n));
      const rep = await api.runBenchmarks({ benchmark_ids: [...selected], seeds: seedList.length ? seedList : [0], quick });
      setResult(rep);
      bm.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const toggle = (id: string, on: boolean) => {
    const n = new Set(selected);
    if (on) n.add(id);
    else n.delete(id);
    setSelected(n);
  };

  return (
    <>
      <PageHeader title="Benchmarks" description="Known-answer problems (and negative controls with no true structure) used to check that modules recover what they should and stay silent when they should." />
      {bm.loading ? <Loading /> : null}
      <ErrorBox error={bm.error} />
      <div className="grid gap-6 xl:grid-cols-3">
        <Card title={`Catalogue (${items.length})`} id="bm-catalogue" className="xl:col-span-2">
          <div className="space-y-4">
            {categories.map((cat) => (
              <fieldset key={cat}>
                <legend className="mb-1 text-sm font-semibold text-slate-800">{cat}</legend>
                <ul className="grid gap-1 md:grid-cols-2">
                  {items
                    .filter((b) => b.category === cat)
                    .map((b) => (
                      <li key={b.id}>
                        <label htmlFor={`bm-${b.id}`} className="flex items-start gap-2 rounded px-1 py-0.5 text-sm hover:bg-slate-50">
                          <input id={`bm-${b.id}`} type="checkbox" className="mt-0.5 h-4 w-4 accent-teal-700" checked={selected.has(b.id)} onChange={(e) => toggle(b.id, e.target.checked)} />
                          <span>
                            <span className="font-mono text-xs">{b.id}</span>
                            {b.negative ? <span className="ml-1 text-xs text-slate-600">(negative control)</span> : null}
                            {b.slow ? <span className="ml-1 text-xs text-amber-800">(slow)</span> : null}
                            <span className="block text-xs text-slate-600">
                              {b.description} · {b.module}/{b.algorithm}
                            </span>
                          </span>
                        </label>
                      </li>
                    ))}
                </ul>
              </fieldset>
            ))}
          </div>
        </Card>
        <div className="space-y-6">
          <Card title="Run" id="bm-run">
            <div className="space-y-3">
              <Notice tone="warning">Benchmarks run synchronously on the server; a large selection can take minutes. Keep this page open until the results appear.</Notice>
              <div className="flex flex-wrap gap-2">
                <button type="button" className={btn.small} onClick={() => setSelected(new Set(items.filter((b) => !b.slow).map((b) => b.id)))}>
                  Select all fast
                </button>
                <button type="button" className={btn.small} onClick={() => setSelected(new Set())}>
                  Clear
                </button>
              </div>
              <div>
                <label htmlFor="bm-seeds" className={labelCls}>Seeds (comma-separated)</label>
                <input id="bm-seeds" className={inputCls} value={seeds} onChange={(e) => setSeeds(e.target.value)} />
              </div>
              <label htmlFor="bm-quick" className="flex items-center gap-2 text-sm">
                <input id="bm-quick" type="checkbox" className="h-4 w-4 accent-teal-700" checked={quick} onChange={(e) => setQuick(e.target.checked)} />
                Quick mode (fewer noise levels)
              </label>
              <ErrorBox error={error} />
              <button type="button" className={btn.primary} disabled={busy || selected.size === 0} onClick={run}>
                {busy ? `Running ${selected.size} benchmark(s)…` : `Run ${selected.size} selected`}
              </button>
              {busy ? <Loading label="Benchmarks running on the server…" /> : null}
            </div>
          </Card>
        </div>
      </div>
      <div className="mt-6 space-y-6">
        {result ? (
          <Card title="Latest result" id="bm-result">
            <ReportView rep={result} />
          </Card>
        ) : null}
        <Card title="Stored benchmark reports" id="bm-history">
          {bm.data?.latest.length ? (
            <div className="space-y-3">
              {bm.data.latest.map((r) => (
                <Collapsible key={r.id} summary={`${r.id} · ${fmtDate(r.created_at)} · ${r.summary.passed}/${r.summary.cells} passed`}>
                  <ReportView rep={r} />
                </Collapsible>
              ))}
            </div>
          ) : (
            <EmptyState title="No benchmark has been run on this installation yet." />
          )}
        </Card>
      </div>
    </>
  );
}
