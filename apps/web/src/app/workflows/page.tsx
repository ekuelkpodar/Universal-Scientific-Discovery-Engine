"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { fmtDate } from "@/lib/format";
import { btn, Card, EmptyState, ErrorBox, hintCls, inputCls, labelCls, Loading, PageHeader, RunStatusBadge, Tag } from "@/components/ui";

function FromTemplate({ name, onSaved }: { name: string; onSaved: (id: string) => void }) {
  const [target, setTarget] = useState("");
  const [timeVar, setTimeVar] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const wf = await api.saveWorkflowFromTemplate(name, target.trim(), timeVar.trim());
      onSaved(wf.id);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={submit} className="mt-3 flex flex-wrap items-end gap-3" aria-label={`Save workflow from template ${name}`}>
      <div>
        <label htmlFor={`tpl-${name}-target`} className={labelCls}>Target variable</label>
        <input id={`tpl-${name}-target`} className={inputCls} value={target} onChange={(e) => setTarget(e.target.value)} placeholder="optional, e.g. N" />
      </div>
      <div>
        <label htmlFor={`tpl-${name}-time`} className={labelCls}>Time variable</label>
        <input id={`tpl-${name}-time`} className={inputCls} value={timeVar} onChange={(e) => setTimeVar(e.target.value)} placeholder="optional, e.g. t" />
      </div>
      <button type="submit" className={btn.primary} disabled={busy}>
        {busy ? "Saving…" : "Save as workflow"}
      </button>
      <div className="w-full">
        <ErrorBox error={error} />
      </div>
    </form>
  );
}

function FromSpec({ onSaved, nodeTypes }: { onSaved: (id: string) => void; nodeTypes: string[] }) {
  const [format, setFormat] = useState<"yaml" | "json">("yaml");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      let wf;
      if (format === "yaml") wf = await api.saveWorkflowYaml(text);
      else {
        let parsed: unknown;
        try {
          parsed = JSON.parse(text);
        } catch {
          throw new Error("The specification is not valid JSON.");
        }
        wf = await api.saveWorkflowJson(parsed);
      }
      onSaved(wf.id);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={submit} className="space-y-3" aria-label="Save workflow from specification">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <label htmlFor="wf-format" className={labelCls}>Format</label>
          <select id="wf-format" className={inputCls} value={format} onChange={(e) => setFormat(e.target.value as "yaml" | "json")}>
            <option value="yaml">YAML</option>
            <option value="json">JSON</option>
          </select>
        </div>
      </div>
      <div>
        <label htmlFor="wf-spec" className={labelCls}>Specification</label>
        <textarea
          id="wf-spec"
          rows={10}
          className={`${inputCls} font-mono text-xs`}
          value={text}
          onChange={(e) => setText(e.target.value)}
          required
          placeholder={format === "yaml" ? "name: my_workflow\nnodes:\n  - id: profile\n    type: data_validation\n  - id: gate\n    type: human_approval\n    depends_on: [profile]" : '{"name": "my_workflow", "nodes": [{"id": "profile", "type": "data_validation"}]}'}
          aria-describedby="wf-spec-hint"
        />
        <p id="wf-spec-hint" className={hintCls}>
          Node types accepted by the server: {nodeTypes.join(", ") || "loading…"}. A <span className="font-mono">human_approval</span> node pauses execution until a person approves it.
        </p>
      </div>
      <ErrorBox error={error} title="Workflow rejected" />
      <button type="submit" className={btn.primary} disabled={busy || !text.trim()}>
        {busy ? "Saving…" : "Save workflow"}
      </button>
    </form>
  );
}

export default function WorkflowsPage() {
  const router = useRouter();
  const templates = useApi(() => api.workflowTemplates(), []);
  const workflows = useApi(() => api.workflows(200), []);
  const wfRuns = useApi(() => api.workflowRuns(50), []);
  const onSaved = (id: string) => router.push(`/workflows/${id}`);

  return (
    <>
      <PageHeader title="Workflows" description="Reproducible pipelines of discovery steps (a DAG). Workflows can include human-approval gates that stop execution until someone approves." />
      <div className="grid gap-6 xl:grid-cols-2">
        <Card title="Templates" id="wf-templates">
          {templates.loading ? (
            <Loading />
          ) : templates.error ? (
            <ErrorBox error={templates.error} />
          ) : (
            <ul className="space-y-4">
              {Object.entries(templates.data?.templates ?? {}).map(([name, t]) => (
                <li key={name} className="rounded-md border border-slate-200 p-3">
                  <p className="font-mono text-sm font-medium text-slate-900">{name}</p>
                  <p className="text-sm text-slate-700">{t.description}</p>
                  <p className="mt-1 flex flex-wrap gap-1">
                    {t.nodes.map((n) => (
                      <Tag key={n.id}>{n.id}</Tag>
                    ))}
                  </p>
                  <FromTemplate name={name} onSaved={onSaved} />
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card title="New workflow from a specification" id="wf-new">
          <FromSpec onSaved={onSaved} nodeTypes={templates.data?.node_types ?? []} />
        </Card>
        <Card title="Saved workflows" id="wf-saved">
          {workflows.loading ? (
            <Loading />
          ) : workflows.error ? (
            <ErrorBox error={workflows.error} />
          ) : workflows.data?.items.length ? (
            <ul className="divide-y divide-slate-100">
              {workflows.data.items.map((w) => (
                <li key={w.id} className="py-2">
                  <Link href={`/workflows/${w.id}`} className="font-medium text-teal-800 underline">
                    {w.name}
                  </Link>
                  <span className="ml-2 font-mono text-xs text-slate-500">{w.id}</span>
                  <p className="text-xs text-slate-600">
                    {w.nodes.length} nodes
                    {w.nodes.some((n) => n.type === "human_approval") ? " · includes a human-approval gate" : ""}
                    {w.description ? ` · ${w.description}` : ""}
                  </p>
                </li>
              ))}
            </ul>
          ) : (
            <EmptyState title="No saved workflows yet.">Save one from a template or a specification.</EmptyState>
          )}
        </Card>
        <Card title="Workflow runs" id="wf-runs" actions={<button type="button" className={btn.small} onClick={wfRuns.reload}>Refresh</button>}>
          {wfRuns.loading ? (
            <Loading />
          ) : wfRuns.error ? (
            <ErrorBox error={wfRuns.error} />
          ) : wfRuns.data?.items.length ? (
            <ul className="divide-y divide-slate-100">
              {wfRuns.data.items.map((r) => (
                <li key={r.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
                  <div>
                    <Link href={`/workflow-runs/${r.id}`} className="font-mono text-xs text-teal-800 underline">
                      {r.id}
                    </Link>
                    <p className="text-xs text-slate-600">
                      {r.workflow_name ?? r.workflow_id} on <span className="font-mono">{r.dataset_id}</span> · {fmtDate(r.started_at)}
                    </p>
                  </div>
                  <RunStatusBadge status={r.status} />
                </li>
              ))}
            </ul>
          ) : (
            <EmptyState title="No workflow has been executed yet." />
          )}
        </Card>
      </div>
    </>
  );
}
