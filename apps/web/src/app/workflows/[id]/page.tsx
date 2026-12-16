"use client";

import { useParams, useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { btn, Card, ErrorBox, hintCls, inputCls, JsonView, KeyValue, labelCls, Loading, Notice, PageHeader } from "@/components/ui";
import { WorkflowNodesTable } from "@/components/WorkflowNodes";

export default function WorkflowDetailPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const wf = useApi(() => api.workflow(id), [id]);
  const yaml = useApi(() => api.workflowYaml(id), [id]);
  const datasets = useApi(() => api.datasets(500), []);
  const [datasetId, setDatasetId] = useState("");
  const [seed, setSeed] = useState("42");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [view, setView] = useState<"yaml" | "json">("yaml");
  const w = wf.data;

  async function execute(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const r = await api.executeWorkflow(id, { dataset_id: datasetId, seed: Number(seed) || 0, wait: false });
      router.push(`/workflow-runs/${r.id}`);
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  }

  if (wf.loading && !w) return <Loading />;
  if (wf.error || !w) return <ErrorBox error={wf.error ?? "not found"} />;
  const gates = w.nodes.filter((n) => n.type === "human_approval");

  return (
    <>
      <PageHeader title={w.name} description={w.description || undefined} />
      {gates.length ? (
        <div className="mb-4">
          <Notice tone="approval" title="Contains human-approval gates">
            Execution pauses at {gates.map((g) => g.id).join(", ")} until a person approves on the workflow-run page.
          </Notice>
        </div>
      ) : null}
      <div className="grid gap-6 xl:grid-cols-3">
        <div className="space-y-6 xl:col-span-2">
          <Card title={`Nodes (${w.nodes.length})`} id="wf-nodes">
            <WorkflowNodesTable nodes={w.nodes} />
          </Card>
          <Card
            title="Specification"
            id="wf-spec"
            actions={
              <div className="flex gap-1" role="group" aria-label="Specification format">
                <button type="button" className={btn.small} aria-pressed={view === "yaml"} onClick={() => setView("yaml")}>
                  YAML
                </button>
                <button type="button" className={btn.small} aria-pressed={view === "json"} onClick={() => setView("json")}>
                  JSON
                </button>
              </div>
            }
          >
            {view === "yaml" ? (
              yaml.error ? (
                <ErrorBox error={yaml.error} />
              ) : (
                <pre className="max-h-[32rem] overflow-auto rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800">{yaml.data?.yaml ?? "…"}</pre>
              )
            ) : (
              <JsonView value={w} maxHeight="32rem" />
            )}
          </Card>
        </div>
        <div className="space-y-6">
          <Card title="Execute" id="wf-exec">
            <form onSubmit={execute} className="space-y-3" aria-label="Execute workflow">
              <div>
                <label htmlFor="wf-ds" className={labelCls}>Dataset</label>
                <select id="wf-ds" className={inputCls} value={datasetId} onChange={(e) => setDatasetId(e.target.value)} required>
                  <option value="">Choose a dataset…</option>
                  {(datasets.data?.items ?? []).map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name}
                    </option>
                  ))}
                </select>
                {datasets.data && datasets.data.items.length === 0 ? <p className={hintCls}>No datasets exist yet; load a demo on the Datasets page.</p> : null}
              </div>
              <div>
                <label htmlFor="wf-seed" className={labelCls}>Seed</label>
                <input id="wf-seed" type="number" step={1} className={inputCls} value={seed} onChange={(e) => setSeed(e.target.value)} />
              </div>
              <ErrorBox error={error} />
              <button type="submit" className={btn.primary} disabled={busy || !datasetId}>
                {busy ? "Starting…" : "Execute workflow"}
              </button>
            </form>
          </Card>
          <Card title="Details" id="wf-meta">
            <KeyValue
              items={[
                ["ID", <span key="i" className="font-mono text-xs">{w.id}</span>],
                ["Project", w.project_id],
                ["Budget", <span key="b" className="font-mono text-xs">{JSON.stringify(w.budget)}</span>],
              ]}
            />
          </Card>
        </div>
      </div>
    </>
  );
}
