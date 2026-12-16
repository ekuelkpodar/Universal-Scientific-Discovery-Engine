"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { fmtDate } from "@/lib/format";
import { btn, Card, Collapsible, ErrorBox, JsonView, KeyValue, Loading, Notice, PageHeader, RunStatusBadge } from "@/components/ui";
import { WorkflowNodesTable } from "@/components/WorkflowNodes";

export default function WorkflowRunPage() {
  const { id } = useParams<{ id: string }>();
  const run = useApi(() => api.workflowRun(id), [id]);
  const r = run.data;
  const spec = useApi(r ? () => api.workflow(r.workflow_id) : null, [r?.workflow_id]);
  const me = useApi(() => api.me(), []);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const reload = run.reload;
  const active = r && (r.status === "queued" || r.status === "running");

  useEffect(() => {
    if (!active) return;
    const t = setInterval(reload, 1500);
    return () => clearInterval(t);
  }, [active, reload]);

  if (run.loading && !r) return <Loading />;
  if (run.error || !r) return <ErrorBox error={run.error ?? "not found"} />;

  const awaiting = Object.entries(r.nodes ?? {}).filter(([, s]) => s.status === "awaiting_approval");
  const approvedPending = awaiting.filter(([n]) => r.approvals?.[n]);
  const approver = me.data?.name;

  async function approve(nodeId: string) {
    setBusy(nodeId);
    setError(null);
    try {
      await api.approveWorkflowNode(id, nodeId);
      reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  async function resume() {
    if (!r) return;
    setBusy("resume");
    setError(null);
    try {
      // wait=true: the asynchronous path re-creates the run document and drops recorded approvals (backend issue)
      await api.executeWorkflow(r.workflow_id, { dataset_id: r.dataset_id, resume_run_id: r.id, wait: true });
      reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  }

  const nodes = spec.data?.nodes ?? Object.keys(r.nodes ?? {}).map((n) => ({ id: n, type: "", module: null, algorithm: null, configuration: {}, target_variables: [], feature_variables: [], time_variable: null, depends_on: [], condition: null, optional: false }));

  return (
    <>
      <PageHeader title={`Workflow run ${r.id}`} description={<>Workflow <Link href={`/workflows/${r.workflow_id}`} className="text-teal-800 underline">{r.workflow_name ?? r.workflow_id}</Link> on dataset <Link href={`/datasets/${r.dataset_id}`} className="font-mono text-xs underline">{r.dataset_id}</Link></>} />
      <ErrorBox error={error} />
      {awaiting.length ? (
        <div className="mb-4">
          <Notice tone="approval" title="Human approval required">
            <p>
              Execution is paused at {awaiting.map(([n]) => n).join(", ")}. Approving is recorded with your name ({approver ?? "…"}) and time. Review the upstream results
              before approving.
            </p>
            {approvedPending.length ? (
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <span>Approved: {approvedPending.map(([n]) => `${n} by ${r.approvals?.[n]?.by}`).join(", ")}. Resume the workflow to continue past the gate.</span>
                <button type="button" className={btn.primary} disabled={busy !== null} onClick={resume}>
                  {busy === "resume" ? "Resuming…" : "Resume workflow"}
                </button>
              </div>
            ) : null}
          </Notice>
        </div>
      ) : null}
      <div className="grid gap-6 xl:grid-cols-3">
        <Card title="Nodes" className="xl:col-span-2" id="wfr-nodes">
          <WorkflowNodesTable
            nodes={nodes}
            states={r.nodes}
            renderAction={(nodeId, st) =>
              st?.status === "awaiting_approval" ? (
                r.approvals?.[nodeId] ? (
                  <p className="mt-1 text-xs text-violet-900">
                    Approved by {r.approvals[nodeId].by} at {fmtDate(r.approvals[nodeId].at)}; resume to continue.
                  </p>
                ) : (
                  <button type="button" className={`${btn.primary} mt-1`} disabled={busy !== null || !approver} onClick={() => approve(nodeId)}>
                    {busy === nodeId ? "Approving…" : `Approve as ${approver ?? "…"}`}
                  </button>
                )
              ) : null
            }
          />
        </Card>
        <Card title="Run" id="wfr-meta">
          <KeyValue
            items={[
              ["Status", <RunStatusBadge key="s" status={r.status} />],
              ["Started", fmtDate(r.started_at)],
              ["Finished", fmtDate(r.finished_at)],
              [
                "Discovery runs",
                r.run_ids?.length ? (
                  <ul key="r">
                    {r.run_ids.map((x) => (
                      <li key={x}>
                        <Link href={`/runs/${x}`} className="font-mono text-xs text-teal-800 underline">
                          {x}
                        </Link>
                      </li>
                    ))}
                  </ul>
                ) : (
                  "none"
                ),
              ],
              ["Approvals", r.approvals && Object.keys(r.approvals).length ? Object.entries(r.approvals).map(([n, a]) => `${n}: ${a.by}`).join("; ") : "none"],
            ]}
          />
          {active ? <p className="mt-3 text-xs text-slate-600" aria-live="polite">Refreshing every 1.5 s while the workflow runs…</p> : null}
        </Card>
      </div>
      <div className="mt-6">
        <Collapsible summary="Raw workflow-run JSON">
          <JsonView value={r} />
        </Collapsible>
      </div>
    </>
  );
}
