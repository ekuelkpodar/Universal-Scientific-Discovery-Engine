"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { api, type ProgressEvent } from "@/lib/api";
import { followRun } from "@/lib/followRun";
import { useApi } from "@/lib/useApi";
import { fmtDate } from "@/lib/format";
import { btn, Card, Collapsible, ErrorBox, JsonView, KeyValue, Loading, PageHeader, ProgressBar, RunStatusBadge } from "@/components/ui";
import { RunResult } from "@/components/RunResult";
import { EpistemicLegend } from "@/components/legends";

export default function RunDetailPage() {
  const { id } = useParams<{ id: string }>();
  const run = useApi(() => api.run(id), [id]);
  const [progress, setProgress] = useState<ProgressEvent | null>(null);
  const [cancelError, setCancelError] = useState<unknown>(null);
  const r = run.data;
  const active = r && (r.status === "queued" || r.status === "running");
  const reload = run.reload;

  useEffect(() => {
    if (!active) return;
    const ctrl = new AbortController();
    followRun(id, (e) => setProgress(e), ctrl.signal).then(
      () => reload(),
      () => undefined,
    );
    return () => ctrl.abort();
  }, [active, id, reload]);

  if (run.loading && !r) return <Loading />;
  if (run.error || !r) return <ErrorBox error={run.error ?? "not found"} />;

  const meta = (
      <div className="mb-6 grid gap-6 lg:grid-cols-2">
        <Card title="Run" id="run-meta">
          <KeyValue
            items={[
              ["Status", <RunStatusBadge key="s" status={progress?.status ?? r.status} />],
              ["Module", <Link key="m" href={`/modules/${r.module_id}`} className="text-teal-800 underline">{r.module_id}</Link>],
              ["Algorithm", r.algorithm || "—"],
              ["Dataset", <Link key="d" href={`/datasets/${r.dataset_id}`} className="font-mono text-xs text-teal-800 underline">{r.dataset_id}</Link>],
              ["Project", r.project_id],
              ["Created", fmtDate(r.created_at)],
              ["Updated", fmtDate(r.updated_at)],
            ]}
          />
          {active ? (
            <div className="mt-3 space-y-1" aria-live="polite">
              <ProgressBar value={progress?.progress ?? r.progress} label="Run progress" />
              <p className="text-sm text-slate-700">{progress?.message || r.message || "Waiting…"}</p>
            </div>
          ) : null}
        </Card>
        <Card title="Request" id="run-request">
          <JsonView value={r.request} maxHeight="18rem" />
        </Card>
      </div>
  );

  return (
    <>
      <PageHeader
        title={r.result ? `Result: ${r.module_id.replace(/_/g, " ")}` : `Run ${r.id}`}
        description={
          <span>
            <span className="font-mono text-xs">{r.id}</span> · dataset{" "}
            <Link href={`/datasets/${r.dataset_id}`} className="font-mono text-xs text-teal-800 underline">
              {r.dataset_id}
            </Link>{" "}
            · {fmtDate(r.created_at)}
          </span>
        }
        actions={
          active ? (
            <button
              type="button"
              className={btn.danger}
              onClick={async () => {
                try {
                  await api.cancelRun(r.id);
                } catch (e) {
                  setCancelError(e);
                }
              }}
            >
              Cancel run
            </button>
          ) : null
        }
      />
      <ErrorBox error={cancelError} />
      {r.result ? null : meta}
      {r.result ? (
        <div className="space-y-4">
          <RunResult result={r.result} />
          <EpistemicLegend compact />
          <Collapsible summary="Run record and request">
            <div className="pt-2">{meta}</div>
          </Collapsible>
          <Collapsible summary="Raw result JSON">
            <JsonView value={r.result} maxHeight="32rem" />
          </Collapsible>
        </div>
      ) : (
        <p className="text-sm text-slate-600">{active ? "The result appears here when the run finishes." : "This run has no result."}</p>
      )}
    </>
  );
}
