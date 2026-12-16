"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { fmtDate, fmtNumber, fmtPercent } from "@/lib/format";
import { btn, Card, Collapsible, EmptyState, ErrorBox, JsonView, KeyValue, Loading, Notice, PageHeader, Tag } from "@/components/ui";
import { Heatmap } from "@/components/charts/Heatmap";
import type { ColumnProfile } from "@/lib/types";

function MiniHist({ h }: { h: ColumnProfile["histogram"] }) {
  if (!h || !h.counts?.length) return null;
  const max = Math.max(...h.counts, 1);
  const w = 80;
  const bw = w / h.counts.length;
  return (
    <svg width={w} height={22} role="img" aria-label={`histogram with ${h.counts.length} bins`} className="block">
      {h.counts.map((c, i) => (
        <rect key={i} x={i * bw + 0.5} y={22 - (c / max) * 20} width={Math.max(0.5, bw - 1)} height={(c / max) * 20} fill="#257de0" />
      ))}
    </svg>
  );
}

const PAGE = 50;

export default function DatasetDetailPage() {
  const { id } = useParams<{ id: string }>();
  const ds = useApi(() => api.dataset(id), [id]);
  const profile = useApi(() => api.datasetProfile(id), [id]);
  const [offset, setOffset] = useState(0);
  const preview = useApi(() => api.datasetPreview(id, PAGE, offset), [id, offset]);
  const d = ds.data;
  const p = profile.data;

  return (
    <>
      <PageHeader
        title={d?.name ?? "Dataset"}
        description={d?.description}
        actions={
          <Link href={`/discovery?dataset=${id}`} className={btn.primary}>
            Analyse in Discovery Lab
          </Link>
        }
      />
      {ds.error ? <ErrorBox error={ds.error} /> : null}
      {d ? (
        <div className="grid gap-6 lg:grid-cols-2">
          <Card title="Descriptor" id="ds-desc">
            {d.is_demo ? (
              <div className="mb-3">
                <Notice tone="warning">Demonstration dataset (synthetic or curated example). Results on it say nothing about real-world systems.</Notice>
              </div>
            ) : null}
            <KeyValue
              items={[
                ["ID", <span key="i" className="font-mono text-xs">{d.id}</span>],
                ["Version", d.version],
                ["Modality", d.modality],
                ["Domain", d.domain],
                ["Rows × columns", `${fmtNumber(d.n_rows)} × ${fmtNumber(d.n_columns)}`],
                ["Time column", d.time_column ?? "—"],
                ["Access", d.access],
                ["Licence", d.license ?? "—"],
                ["Source", `${d.source_format}${d.source_filename ? ` (${d.source_filename})` : ""}`],
                ["SHA-256", <span key="h" className="break-all font-mono text-xs">{d.content_sha256}</span>],
                ["Created", fmtDate(d.created_at)],
              ]}
            />
            <div className="mt-3">
              <Collapsible summary="Provenance">
                <JsonView value={d.provenance} />
              </Collapsible>
            </div>
          </Card>
          <Card title="Features" id="ds-features">
            <table className="w-full text-left text-sm">
              <caption className="sr-only">Features</caption>
              <thead>
                <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
                  <th scope="col" className="py-1.5 pr-3 font-medium">Name</th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">Type</th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">Role</th>
                  <th scope="col" className="py-1.5 font-medium">Unit</th>
                </tr>
              </thead>
              <tbody>
                {d.features.map((f) => (
                  <tr key={f.name} className="border-b border-slate-100">
                    <td className="py-1.5 pr-3 font-mono">{f.name}</td>
                    <td className="py-1.5 pr-3 text-slate-700">{f.dtype}</td>
                    <td className="py-1.5 pr-3 text-slate-700">{f.role}</td>
                    <td className="py-1.5 text-slate-700">{f.unit ?? <span className="text-slate-500">not given</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </div>
      ) : ds.loading ? (
        <Loading />
      ) : null}

      <div className="mt-6 space-y-6">
        <Card title="Profile" id="ds-profile">
          {profile.loading ? (
            <Loading label="Profiling…" />
          ) : profile.error ? (
            <ErrorBox error={profile.error} />
          ) : p ? (
            <div className="space-y-4">
              <p className="text-sm text-slate-700">
                {fmtNumber(p.n_rows)} rows, {fmtNumber(p.n_columns)} columns, {fmtNumber(p.n_duplicate_rows)} duplicate rows
                {p.memory_bytes !== undefined ? `, ${fmtNumber(p.memory_bytes)} bytes in memory` : ""}.
              </p>
              {p.warnings?.length ? (
                <Notice tone="warning" title="Profile warnings">
                  <ul className="list-disc pl-5">
                    {p.warnings.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                </Notice>
              ) : null}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <caption className="sr-only">Column statistics</caption>
                  <thead>
                    <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
                      {["Column", "Kind", "Missing", "Unique", "Mean", "SD", "Min", "Median", "Max", "IQR outliers", "Distribution"].map((h) => (
                        <th key={h} scope="col" className="py-1.5 pr-3 font-medium">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {p.columns.map((c) => (
                      <tr key={c.name} className="border-b border-slate-100 align-middle">
                        <th scope="row" className="py-1.5 pr-3 font-mono font-normal">
                          {c.name}
                          {c.is_constant ? <span className="ml-1"><Tag>constant</Tag></span> : null}
                        </th>
                        <td className="py-1.5 pr-3 text-slate-700">{c.kind}</td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">
                          {fmtNumber(c.n_missing)} <span className="text-slate-500">({fmtPercent(c.missing_fraction, 1)})</span>
                          <span className="mt-0.5 block h-1 w-16 rounded bg-slate-200" aria-hidden="true">
                            <span className="block h-1 rounded bg-orange-500" style={{ width: `${Math.min(100, c.missing_fraction * 100)}%` }} />
                          </span>
                        </td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">{fmtNumber(c.n_unique)}</td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">{fmtNumber(c.mean)}</td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">{fmtNumber(c.std)}</td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">{fmtNumber(c.min)}</td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">{fmtNumber(c.median)}</td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">{fmtNumber(c.max)}</td>
                        <td className="py-1.5 pr-3 font-mono tabular-nums">{fmtNumber(c.n_iqr_outliers)}</td>
                        <td className="py-1.5">
                          <MiniHist h={c.histogram} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {p.correlation && p.correlation.columns.length > 1 ? (
                <div className="max-w-xl">
                  <h3 className="mb-1 text-sm font-medium text-slate-800">Pearson correlation (numeric columns)</h3>
                  <Heatmap z={p.correlation.matrix} xLabels={p.correlation.columns} yLabels={p.correlation.columns} ariaLabel="Correlation matrix" />
                </div>
              ) : null}
              {p.time ? (
                <Collapsible summary="Time axis">
                  <JsonView value={p.time} />
                </Collapsible>
              ) : null}
            </div>
          ) : null}
        </Card>

        <Card
          title="Preview"
          id="ds-preview"
          actions={
            preview.data ? (
              <div className="flex items-center gap-2 text-sm">
                <span className="text-slate-600">
                  rows {fmtNumber(Math.min(preview.data.n_rows, offset + 1))}–{fmtNumber(Math.min(preview.data.n_rows, offset + PAGE))} of {fmtNumber(preview.data.n_rows)}
                </span>
                <button type="button" className={btn.small} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
                  Previous
                </button>
                <button type="button" className={btn.small} disabled={offset + PAGE >= preview.data.n_rows} onClick={() => setOffset(offset + PAGE)}>
                  Next
                </button>
              </div>
            ) : null
          }
        >
          {preview.loading && !preview.data ? (
            <Loading />
          ) : preview.error ? (
            <ErrorBox error={preview.error} />
          ) : preview.data && preview.data.rows.length ? (
            <div className="max-h-[28rem] overflow-auto">
              <table className="w-full text-left text-xs">
                <caption className="sr-only">Data preview</caption>
                <thead className="sticky top-0 bg-white">
                  <tr className="border-b border-slate-200">
                    <th scope="col" className="py-1 pr-3 font-medium text-slate-500">#</th>
                    {preview.data.columns.map((c) => (
                      <th key={c} scope="col" className="py-1 pr-3 font-mono font-medium text-slate-700">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.data.rows.map((r, i) => (
                    <tr key={i} className="border-b border-slate-100">
                      <td className="py-0.5 pr-3 text-slate-500">{offset + i}</td>
                      {r.map((v, j) => (
                        <td key={j} className="py-0.5 pr-3 font-mono tabular-nums text-slate-900">
                          {v === null ? <span className="text-orange-700">null</span> : fmtNumber(v, 6)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState title="The dataset has no rows." />
          )}
        </Card>
      </div>
    </>
  );
}
