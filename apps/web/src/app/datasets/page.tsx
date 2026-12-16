"use client";

import Link from "next/link";
import { useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { fmtDate, fmtNumber } from "@/lib/format";
import { btn, Card, EmptyState, ErrorBox, hintCls, inputCls, labelCls, Loading, PageHeader, Tag } from "@/components/ui";
import { DemoLoader } from "@/components/DemoLoader";
import type { Dataset } from "@/lib/types";

function UploadForm({ onUploaded }: { onUploaded: (d: Dataset) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [timeColumn, setTimeColumn] = useState("");
  const [units, setUnits] = useState("");
  const [domain, setDomain] = useState("general");
  const [access, setAccess] = useState("private");
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [unitsError, setUnitsError] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setUnitsError(null);
    if (!file) return;
    if (units.trim()) {
      try {
        const parsed = JSON.parse(units);
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) throw new Error("not an object");
      } catch {
        setUnitsError('Units must be a JSON object, for example {"t": "s", "height": "m"}.');
        return;
      }
    }
    const fd = new FormData();
    fd.append("file", file);
    if (name.trim()) fd.append("name", name.trim());
    if (timeColumn.trim()) fd.append("time_column", timeColumn.trim());
    if (units.trim()) fd.append("units", units.trim());
    fd.append("domain", domain.trim() || "general");
    fd.append("access", access);
    if (description.trim()) fd.append("description", description.trim());
    setBusy(true);
    try {
      const d = await api.uploadDataset(fd);
      onUploaded(d);
      setFile(null);
      setName("");
      (e.target as HTMLFormElement).reset();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="space-y-3" aria-label="Upload dataset">
      <div>
        <label htmlFor="up-file" className={labelCls}>
          File <span className="text-red-700">*</span>
        </label>
        <input id="up-file" type="file" required className="mt-1 block w-full text-sm text-slate-800 file:mr-3 file:rounded file:border file:border-slate-300 file:bg-white file:px-3 file:py-1.5 file:text-sm" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        <p className={hintCls}>CSV, TSV, Parquet, JSON or Excel; the server validates the format and size.</p>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <div>
          <label htmlFor="up-name" className={labelCls}>Name</label>
          <input id="up-name" className={inputCls} value={name} onChange={(e) => setName(e.target.value)} placeholder="defaults to the file name" />
        </div>
        <div>
          <label htmlFor="up-time" className={labelCls}>Time column</label>
          <input id="up-time" className={inputCls} value={timeColumn} onChange={(e) => setTimeColumn(e.target.value)} placeholder="e.g. t" />
        </div>
        <div>
          <label htmlFor="up-domain" className={labelCls}>Domain</label>
          <input id="up-domain" className={inputCls} value={domain} onChange={(e) => setDomain(e.target.value)} />
        </div>
        <div>
          <label htmlFor="up-access" className={labelCls}>Access level</label>
          <select id="up-access" className={inputCls} value={access} onChange={(e) => setAccess(e.target.value)}>
            <option value="private">private</option>
            <option value="project">project</option>
            <option value="public">public</option>
            <option value="restricted">restricted</option>
          </select>
        </div>
      </div>
      <div>
        <label htmlFor="up-units" className={labelCls}>Units (JSON object)</label>
        <textarea id="up-units" rows={2} className={`${inputCls} font-mono`} value={units} onChange={(e) => setUnits(e.target.value)} placeholder='{"t": "s", "height": "m"}' aria-describedby="up-units-hint" aria-invalid={unitsError ? true : undefined} />
        <p id="up-units-hint" className={hintCls}>Column name to unit. Used by dimensional-consistency checks.</p>
        {unitsError ? <p className="mt-1 text-sm text-red-800">{unitsError}</p> : null}
      </div>
      <div>
        <label htmlFor="up-desc" className={labelCls}>Description</label>
        <input id="up-desc" className={inputCls} value={description} onChange={(e) => setDescription(e.target.value)} />
      </div>
      <ErrorBox error={error} title="Upload failed" />
      <button type="submit" className={btn.primary} disabled={!file || busy}>
        {busy ? "Uploading…" : "Upload dataset"}
      </button>
    </form>
  );
}

export default function DatasetsPage() {
  const list = useApi(() => api.datasets(500), []);
  const [last, setLast] = useState<Dataset | null>(null);
  const items = list.data?.items ?? [];

  return (
    <>
      <PageHeader title="Datasets" description="Datasets are versioned and content-hashed; every run records the hash of the data it analysed." />
      <div className="grid gap-6 xl:grid-cols-3">
        <Card title={`Datasets${list.data ? ` (${items.length}${items.length >= 500 ? "+" : ""})` : ""}`} className="xl:col-span-2" id="ds-list">
          {list.loading ? (
            <Loading />
          ) : list.error ? (
            <ErrorBox error={list.error} />
          ) : items.length === 0 ? (
            <EmptyState title="No datasets yet.">Load a demo dataset or upload a file using the panels on this page.</EmptyState>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <caption className="sr-only">Datasets</caption>
                <thead>
                  <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
                    <th scope="col" className="py-2 pr-3 font-medium">Name</th>
                    <th scope="col" className="py-2 pr-3 font-medium">Modality / domain</th>
                    <th scope="col" className="py-2 pr-3 text-right font-medium">Rows</th>
                    <th scope="col" className="py-2 pr-3 text-right font-medium">Cols</th>
                    <th scope="col" className="py-2 pr-3 font-medium">Access</th>
                    <th scope="col" className="py-2 font-medium">Created</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((d) => (
                    <tr key={d.id} className={`border-b border-slate-100 hover:bg-slate-50 ${last?.id === d.id ? "bg-emerald-50" : ""}`}>
                      <td className="py-2 pr-3">
                        <Link href={`/datasets/${d.id}`} className="font-medium text-teal-800 underline">
                          {d.name}
                        </Link>
                        <span className="block font-mono text-xs text-slate-500">{d.id}</span>
                        {d.is_demo ? <span className="mt-0.5 inline-block"><Tag>demo / synthetic</Tag></span> : null}
                      </td>
                      <td className="py-2 pr-3 text-slate-700">
                        {d.modality}
                        <span className="block text-xs text-slate-500">{d.domain}</span>
                      </td>
                      <td className="py-2 pr-3 text-right font-mono tabular-nums">{fmtNumber(d.n_rows)}</td>
                      <td className="py-2 pr-3 text-right font-mono tabular-nums">{fmtNumber(d.n_columns)}</td>
                      <td className="py-2 pr-3 text-slate-700">{d.access}</td>
                      <td className="whitespace-nowrap py-2 text-slate-600">{fmtDate(d.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
        <div className="space-y-6">
          <Card title="Upload" id="ds-upload">
            <UploadForm
              onUploaded={(d) => {
                setLast(d);
                list.reload();
              }}
            />
            {last ? (
              <p role="status" className="mt-3 text-sm text-emerald-900">
                Uploaded <Link className="underline" href={`/datasets/${last.id}`}>{last.name}</Link>.
              </p>
            ) : null}
          </Card>
          <Card title="Demo datasets" id="ds-demos">
            <DemoLoader onLoaded={() => list.reload()} />
          </Card>
        </div>
      </div>
    </>
  );
}
