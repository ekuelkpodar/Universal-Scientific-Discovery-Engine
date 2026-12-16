"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState, type FormEvent } from "react";
import { api, downloadFile } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { fmtDate } from "@/lib/format";
import type { ExportResult } from "@/lib/types";
import { btn, Card, EmptyState, ErrorBox, hintCls, inputCls, labelCls, Loading, Notice, PageHeader, RunStatusBadge } from "@/components/ui";
import { Markdown } from "@/components/Markdown";

function ReportsInner() {
  const router = useRouter();
  const search = useSearchParams();
  const reportId = search.get("report");
  const runs = useApi(() => api.runs({ limit: 200 }), []);
  const reports = useApi(() => api.reports(100), []);
  const report = useApi(reportId ? () => api.report(reportId) : null, [reportId]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [title, setTitle] = useState("USDE research report");
  const [rawData, setRawData] = useState(false);
  const [authorisedBy, setAuthorisedBy] = useState("");
  const [busy, setBusy] = useState<"report" | "export" | "download" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [exported, setExported] = useState<ExportResult | null>(null);
  const runItems = (runs.data?.items ?? []).filter((r) => r.status === "succeeded" || r.status === "inconclusive");

  async function createReport(e: FormEvent) {
    e.preventDefault();
    setBusy("report");
    setError(null);
    try {
      const rep = await api.createReport({ run_ids: [...selected], title });
      reports.reload();
      router.push(`/reports?report=${rep.id}`, { scroll: false });
    } catch (err) {
      setError(err);
    } finally {
      setBusy(null);
    }
  }

  async function createExport() {
    setBusy("export");
    setError(null);
    setExported(null);
    try {
      setExported(await api.createExport({ run_ids: [...selected], title, include_raw_data: rawData, authorised_by: authorisedBy.trim() || null }));
    } catch (err) {
      setError(err);
    } finally {
      setBusy(null);
    }
  }

  async function download(ex: ExportResult) {
    setBusy("download");
    try {
      await downloadFile(ex.download, `${ex.id}.zip`);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(null);
    }
  }

  const toggle = (id: string, on: boolean) => {
    const n = new Set(selected);
    if (on) n.add(id);
    else n.delete(id);
    setSelected(n);
  };

  return (
    <div className="grid gap-6 xl:grid-cols-5">
      <div className="space-y-6 xl:col-span-2">
        <Card title="1. Select runs" id="rep-runs">
          {runs.loading ? (
            <Loading />
          ) : runs.error ? (
            <ErrorBox error={runs.error} />
          ) : runItems.length === 0 ? (
            <EmptyState title="No finished runs yet.">
              Reports summarise succeeded or inconclusive runs. Start one in the <Link href="/discovery" className="text-teal-800 underline">Discovery Lab</Link>.
            </EmptyState>
          ) : (
            <fieldset>
              <legend className="sr-only">Runs to include</legend>
              <div className="mb-2 flex gap-2">
                <button type="button" className={btn.small} onClick={() => setSelected(new Set(runItems.map((r) => r.id)))}>
                  Select all ({runItems.length})
                </button>
                <button type="button" className={btn.small} onClick={() => setSelected(new Set())}>
                  Clear
                </button>
              </div>
              <ul className="max-h-96 space-y-1 overflow-y-auto">
                {runItems.map((r) => (
                  <li key={r.id}>
                    <label htmlFor={`rep-run-${r.id}`} className="flex items-start gap-2 rounded px-1 py-1 text-sm hover:bg-slate-50">
                      <input id={`rep-run-${r.id}`} type="checkbox" className="mt-0.5 h-4 w-4 accent-teal-700" checked={selected.has(r.id)} onChange={(e) => toggle(r.id, e.target.checked)} />
                      <span className="min-w-0">
                        <span className="flex flex-wrap items-center gap-2">
                          <span className="text-slate-900">{r.module_id}</span>
                          <RunStatusBadge status={r.status} />
                        </span>
                        <span className="block truncate text-xs text-slate-600">{r.message}</span>
                        <span className="block font-mono text-[11px] text-slate-500">
                          {r.id} · {fmtDate(r.created_at)}
                        </span>
                      </span>
                    </label>
                  </li>
                ))}
              </ul>
            </fieldset>
          )}
        </Card>
        <Card title="2. Create" id="rep-create">
          <form onSubmit={createReport} className="space-y-3" aria-label="Create report or export">
            <div>
              <label htmlFor="rep-title" className={labelCls}>Title</label>
              <input id="rep-title" className={inputCls} value={title} onChange={(e) => setTitle(e.target.value)} required />
            </div>
            <button type="submit" className={btn.primary} disabled={selected.size === 0 || busy !== null}>
              {busy === "report" ? "Creating…" : `Create report from ${selected.size} run(s)`}
            </button>
            <hr className="border-slate-200" />
            <p className="text-sm text-slate-700">An export package is a zip with the report, run results, claims and provenance.</p>
            <label htmlFor="rep-raw" className="flex items-center gap-2 text-sm">
              <input id="rep-raw" type="checkbox" className="h-4 w-4 accent-teal-700" checked={rawData} onChange={(e) => setRawData(e.target.checked)} />
              Include raw data
            </label>
            {rawData ? (
              <Notice tone="approval" title="Raw data export">
                Raw data may be sensitive. Record who authorised including it.
                <div className="mt-2">
                  <label htmlFor="rep-auth" className={labelCls}>Authorised by</label>
                  <input id="rep-auth" className={inputCls} value={authorisedBy} onChange={(e) => setAuthorisedBy(e.target.value)} placeholder="name of the approver" />
                  <p className={hintCls}>The server decides whether raw data may leave; restricted datasets may be refused.</p>
                </div>
              </Notice>
            ) : null}
            <button type="button" className={btn.secondary} disabled={selected.size === 0 || busy !== null} onClick={createExport}>
              {busy === "export" ? "Packaging…" : "Create export package"}
            </button>
            {exported ? (
              <div role="status" className="rounded-md border border-emerald-300 bg-emerald-50 p-3 text-sm text-emerald-950">
                Export <span className="font-mono">{exported.id}</span> is ready.{" "}
                <button type="button" className={btn.small} onClick={() => download(exported)} disabled={busy !== null}>
                  {busy === "download" ? "Downloading…" : "Download zip"}
                </button>
              </div>
            ) : null}
            <ErrorBox error={error} />
          </form>
        </Card>
      </div>
      <div className="space-y-6 xl:col-span-3">
        <Card title="Reports" id="rep-list">
          {reports.loading ? (
            <Loading />
          ) : reports.error ? (
            <ErrorBox error={reports.error} />
          ) : reports.data?.items.length ? (
            <ul className="divide-y divide-slate-100">
              {reports.data.items.map((r) => (
                <li key={r.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
                  <div>
                    <Link href={`/reports?report=${r.id}`} scroll={false} aria-current={r.id === reportId ? "true" : undefined} className={`font-medium underline ${r.id === reportId ? "text-slate-900" : "text-teal-800"}`}>
                      {r.title}
                    </Link>
                    <p className="text-xs text-slate-600">
                      {r.run_ids.length} run(s) · {fmtDate(r.created_at)} · <span className="font-mono">{r.id}</span>
                    </p>
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <EmptyState title="No reports yet.">Select runs and create one.</EmptyState>
          )}
        </Card>
        {reportId ? (
          <Card title="Report" id="rep-view">
            {report.loading ? <Loading /> : report.error ? <ErrorBox error={report.error} /> : report.data ? <Markdown source={report.data.markdown} /> : null}
          </Card>
        ) : null}
      </div>
    </div>
  );
}

export default function ReportsPage() {
  return (
    <>
      <PageHeader title="Reports & Exports" description="Reports are generated by the server from stored runs, with each claim's epistemic status, assumptions and provenance. Nothing is added by the browser." />
      <Suspense fallback={<Loading />}>
        <ReportsInner />
      </Suspense>
    </>
  );
}
