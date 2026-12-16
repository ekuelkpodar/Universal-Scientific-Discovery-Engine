"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { btn, Card, EmptyState, ErrorBox, inputCls, labelCls, Loading, PageHeader } from "@/components/ui";
import { RunsTable } from "@/components/RunsTable";
import Link from "next/link";

const STATUSES = ["queued", "running", "succeeded", "inconclusive", "failed", "cancelled"];
const PAGE = 50;

export default function RunsPage() {
  const [status, setStatus] = useState("");
  const [moduleFilter, setModuleFilter] = useState("");
  const [offset, setOffset] = useState(0);
  const runs = useApi(() => api.runs({ status: status || undefined, limit: PAGE, offset }), [status, offset]);
  const items = (runs.data?.items ?? []).filter((r) => !moduleFilter || r.module_id === moduleFilter);
  const moduleIds = [...new Set((runs.data?.items ?? []).map((r) => r.module_id))].sort();

  return (
    <>
      <PageHeader title="Runs" description="History of discovery runs. Each run stores its request, the dataset hash, the seed and package versions." />
      <Card
        id="runs"
        title="Run history"
        actions={
          <button type="button" className={btn.small} onClick={runs.reload}>
            Refresh
          </button>
        }
      >
        <div className="mb-4 flex flex-wrap items-end gap-3">
          <div>
            <label htmlFor="runs-status" className={labelCls}>Status</label>
            <select
              id="runs-status"
              className={inputCls}
              value={status}
              onChange={(e) => {
                setStatus(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">all</option>
              {STATUSES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="runs-module" className={labelCls}>Module (this page)</label>
            <select id="runs-module" className={inputCls} value={moduleFilter} onChange={(e) => setModuleFilter(e.target.value)}>
              <option value="">all</option>
              {moduleIds.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
        </div>
        {runs.loading ? (
          <Loading />
        ) : runs.error ? (
          <ErrorBox error={runs.error} />
        ) : items.length ? (
          <RunsTable runs={items} caption="Discovery runs" />
        ) : (
          <EmptyState title={status || moduleFilter || offset ? "No runs match these filters." : "No runs yet."}>
            Start one in the <Link href="/discovery" className="text-teal-800 underline">Discovery Lab</Link>.
          </EmptyState>
        )}
        <div className="mt-3 flex items-center gap-2 text-sm">
          <button type="button" className={btn.small} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
            Previous
          </button>
          <button type="button" className={btn.small} disabled={(runs.data?.count ?? 0) < PAGE} onClick={() => setOffset(offset + PAGE)}>
            Next
          </button>
          <span className="text-slate-600">
            {runs.data ? `items ${offset + 1}–${offset + runs.data.count}` : ""}
          </span>
        </div>
      </Card>
    </>
  );
}
