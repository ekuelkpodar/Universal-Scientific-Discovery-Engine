"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { api, type ProgressEvent } from "@/lib/api";
import { followRun, type FollowMode } from "@/lib/followRun";
import { useApi } from "@/lib/useApi";
import { moduleStatusStyle, MODULE_STATUS } from "@/lib/status";
import { newIdempotencyKey, titleCase } from "@/lib/format";
import type { ModuleDescriptor, Run } from "@/lib/types";
import { btn, Card, EmptyState, ErrorBox, hintCls, inputCls, labelCls, Loading, ModuleStatusBadge, Notice, PageHeader, ProgressBar, RunStatusBadge } from "@/components/ui";
import { buildConfiguration, ParamForm, type ParamValues } from "@/components/ParamForm";
import { RunResult } from "@/components/RunResult";
import { EpistemicLegend } from "@/components/legends";

function VariableChecklist({ legend, columns, selected, onChange, idPrefix, disabledCols = [] }: { legend: string; columns: string[]; selected: string[]; onChange: (v: string[]) => void; idPrefix: string; disabledCols?: string[] }) {
  return (
    <fieldset>
      <legend className={labelCls}>{legend}</legend>
      <div className="mt-1 flex max-h-40 flex-wrap gap-x-4 gap-y-1 overflow-y-auto rounded-md border border-slate-200 p-2">
        {columns.length === 0 ? <span className="text-sm text-slate-500">Choose a dataset first.</span> : null}
        {columns.map((c) => {
          const id = `${idPrefix}-${c}`;
          return (
            <label key={c} htmlFor={id} className="inline-flex items-center gap-1.5 text-sm text-slate-800">
              <input
                id={id}
                type="checkbox"
                className="h-4 w-4 accent-teal-700"
                checked={selected.includes(c)}
                disabled={disabledCols.includes(c)}
                onChange={(e) => onChange(e.target.checked ? [...selected, c] : selected.filter((x) => x !== c))}
              />
              <span className="font-mono">{c}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

function groupModules(mods: ModuleDescriptor[]) {
  const groups = new Map<string, { title: string; items: ModuleDescriptor[] }>();
  for (const m of mods) {
    const g = groups.get(m.category) ?? { title: m.category_title ?? titleCase(m.category), items: [] };
    g.items.push(m);
    groups.set(m.category, g);
  }
  return [...groups.values()];
}

function DiscoveryLab() {
  const router = useRouter();
  const search = useSearchParams();
  const datasets = useApi(() => api.datasets(500), []);
  const modules = useApi(() => api.modules(), []);
  const me = useApi(() => api.me(), []);

  const [datasetId, setDatasetId] = useState(search.get("dataset") ?? "");
  const [moduleId, setModuleId] = useState(search.get("module") ?? "");
  const [algorithm, setAlgorithm] = useState("");
  const [targets, setTargets] = useState<string[]>([]);
  const [features, setFeatures] = useState<string[]>([]);
  const [timeVarChoice, setTimeVar] = useState<string | null>(null);
  const [params, setParams] = useState<ParamValues>({});
  const [constraints, setConstraints] = useState("");
  const [seed, setSeed] = useState("42");
  const [ack, setAck] = useState(false);
  const [formErrors, setFormErrors] = useState<string[]>([]);

  const [run, setRun] = useState<Run | null>(null);
  const [progress, setProgress] = useState<ProgressEvent | null>(null);
  const [mode, setMode] = useState<FollowMode | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const abortRef = useRef<AbortController | null>(null);

  const dataset = datasets.data?.items.find((d) => d.id === datasetId);
  const mod = modules.data?.items.find((m) => m.id === moduleId);
  const algo = mod?.algorithms.find((a) => a.id === algorithm);
  // null = use the dataset's declared time column
  const timeVar = timeVarChoice ?? dataset?.time_column ?? "";
  const columns = useMemo(() => dataset?.features.map((f) => f.name) ?? [], [dataset]);
  const runnable = mod ? moduleStatusStyle(mod.status).runnable && mod.algorithms.some((a) => moduleStatusStyle(a.status).runnable) : false;
  const active = run && (run.status === "queued" || run.status === "running");

  useEffect(() => () => abortRef.current?.abort(), []);

  function selectDataset(id: string) {
    setDatasetId(id);
    setTargets([]);
    setFeatures([]);
    setTimeVar(null);
    router.replace(`/discovery?${new URLSearchParams({ ...(id ? { dataset: id } : {}), ...(moduleId ? { module: moduleId } : {}) })}`, { scroll: false });
  }

  function selectModule(id: string) {
    setModuleId(id);
    setAlgorithm("");
    setParams({});
    setAck(false);
    router.replace(`/discovery?${new URLSearchParams({ ...(datasetId ? { dataset: datasetId } : {}), ...(id ? { module: id } : {}) })}`, { scroll: false });
  }


  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!mod || !dataset) return;
    const errs: string[] = [];
    const { config, errors } = buildConfiguration(algo?.parameters ?? {}, params);
    errs.push(...errors);
    let cons: Record<string, unknown> = {};
    if (constraints.trim()) {
      try {
        const parsed = JSON.parse(constraints);
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) throw new Error();
        cons = parsed;
      } catch {
        errs.push("constraints must be a JSON object");
      }
    }
    const seedN = Number(seed);
    if (!Number.isInteger(seedN)) errs.push("random seed must be an integer");
    if (mod.requires_human_approval && !ack) errs.push("acknowledge the human-approval notice first");
    setFormErrors(errs);
    if (errs.length) return;

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setError(null);
    setRun(null);
    setProgress(null);
    setMode(null);
    setSubmitting(true);
    try {
      const created = await api.runModule(
        mod.id,
        {
          dataset_id: dataset.id,
          algorithm: algorithm || null,
          target_variables: targets,
          feature_variables: features,
          time_variable: timeVar || null,
          configuration: config,
          constraints: cons,
          random_seed: seedN,
        },
        { idempotencyKey: newIdempotencyKey() },
      );
      setRun(created);
      setSubmitting(false);
      await followRun(
        created.id,
        (ev, m) => {
          setProgress(ev);
          setMode(m);
          setRun((r) => (r ? { ...r, status: ev.status as Run["status"], progress: ev.progress ?? r.progress, message: ev.message ?? r.message } : r));
        },
        ctrl.signal,
      );
      setRun(await api.run(created.id));
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) setError(err);
    } finally {
      setSubmitting(false);
    }
  }

  async function cancel() {
    if (!run) return;
    try {
      await api.cancelRun(run.id);
    } catch (err) {
      setError(err);
    }
  }

  if (datasets.loading || modules.loading) return <Loading />;
  const loadError = datasets.error || modules.error;
  if (loadError) return <ErrorBox error={loadError} />;
  const dsItems = datasets.data?.items ?? [];

  return (
    <>
      {dsItems.length === 0 ? (
        <div className="mb-6">
          <EmptyState title="No datasets exist yet.">
            <Link href="/datasets" className="text-teal-800 underline">Load a demo dataset or upload one</Link> first.
          </EmptyState>
        </div>
      ) : null}
      <form onSubmit={submit} className="grid gap-6 xl:grid-cols-5" aria-label="Configure discovery run">
        <Card title="1. Data and method" className="xl:col-span-2" id="dl-setup">
          <div className="space-y-4">
            <div>
              <label htmlFor="dl-dataset" className={labelCls}>Dataset</label>
              <select id="dl-dataset" className={inputCls} value={datasetId} onChange={(e) => selectDataset(e.target.value)} required>
                <option value="">Choose a dataset…</option>
                {dsItems.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.n_rows}×{d.n_columns}, {d.modality})
                  </option>
                ))}
              </select>
              {dataset ? (
                <p className={hintCls}>
                  <Link href={`/datasets/${dataset.id}`} className="underline">Profile and preview</Link> · {dataset.domain}
                  {dataset.is_demo ? " · demo (synthetic) data" : ""}
                </p>
              ) : null}
            </div>
            <div>
              <label htmlFor="dl-module" className={labelCls}>Module</label>
              <select id="dl-module" className={inputCls} value={moduleId} onChange={(e) => selectModule(e.target.value)} required aria-describedby="dl-module-hint">
                <option value="">Choose a module…</option>
                {groupModules(modules.data?.items ?? []).map((g) => (
                  <optgroup key={g.title} label={g.title}>
                    {g.items.map((m) => {
                      const st = moduleStatusStyle(m.status);
                      return (
                        <option key={m.id} value={m.id} disabled={!st.runnable}>
                          {m.number}. {m.name} [{st.label}{st.runnable ? "" : ", cannot run"}]
                        </option>
                      );
                    })}
                  </optgroup>
                ))}
              </select>
              <p id="dl-module-hint" className={hintCls}>
                Planned and unavailable modules are listed but disabled. <Link href="/modules" className="underline">Module catalogue</Link>
              </p>
            </div>
            {mod ? (
              <div className="rounded-md border border-slate-200 bg-slate-50 p-3 text-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <ModuleStatusBadge status={mod.status} />
                  <Link href={`/modules/${mod.id}`} className="text-teal-800 underline">
                    {mod.name}
                  </Link>
                </div>
                {mod.description ? <p className="mt-1 text-slate-700">{mod.description}</p> : null}
                {!runnable ? <p className="mt-1 font-medium text-red-800">This module cannot be run: {mod.limitations.join("; ") || moduleStatusStyle(mod.status).explanation}</p> : null}
                {mod.status === "experimental" ? <p className="mt-1 text-amber-900">{MODULE_STATUS.experimental.explanation}</p> : null}
              </div>
            ) : null}
            {mod && mod.algorithms.length ? (
              <div>
                <label htmlFor="dl-algo" className={labelCls}>Algorithm</label>
                <select
                  id="dl-algo"
                  className={inputCls}
                  value={algorithm}
                  onChange={(e) => {
                    setAlgorithm(e.target.value);
                    setParams({});
                  }}
                >
                  <option value="">Module default (chosen by the module from the data)</option>
                  {mod.algorithms.map((a) => {
                    const st = moduleStatusStyle(a.status);
                    return (
                      <option key={a.id} value={a.id} disabled={!st.runnable}>
                        {a.name} [{st.label}]
                      </option>
                    );
                  })}
                </select>
                {algo ? (
                  <div className="mt-1 text-xs text-slate-600">
                    <p>{algo.description}</p>
                    {algo.limitations.length ? <p className="mt-0.5">Limitations: {algo.limitations.join("; ")}</p> : null}
                  </div>
                ) : null}
              </div>
            ) : null}
            {mod?.input_schema && Object.keys(mod.input_schema).length ? (
              <div className="rounded-md border border-sky-200 bg-sky-50 p-2 text-xs text-sky-950">
                <p className="font-medium">What this module expects</p>
                <ul className="mt-0.5 list-disc pl-4">
                  {Object.entries(mod.input_schema).map(([k, v]) => (
                    <li key={k}>
                      <span className="font-mono">{k}</span>: {typeof v === "string" ? v : JSON.stringify(v)}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        </Card>

        <Card title="2. Variables and parameters" className="xl:col-span-3" id="dl-vars">
          <div className="space-y-4">
            <VariableChecklist legend="Target variables" columns={columns} selected={targets} onChange={setTargets} idPrefix="dl-target" disabledCols={timeVar ? [timeVar] : []} />
            <VariableChecklist legend="Feature variables (empty = module default)" columns={columns} selected={features} onChange={setFeatures} idPrefix="dl-feat" />
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="dl-time" className={labelCls}>Time variable</label>
                <select id="dl-time" className={inputCls} value={timeVar} onChange={(e) => setTimeVar(e.target.value)}>
                  <option value="">none</option>
                  {columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="dl-seed" className={labelCls}>Random seed</label>
                <input id="dl-seed" type="number" step={1} className={inputCls} value={seed} onChange={(e) => setSeed(e.target.value)} />
              </div>
            </div>
            {algo ? (
              <fieldset>
                <legend className="mb-2 text-sm font-semibold text-slate-800">Parameters of {algo.name}</legend>
                <ParamForm params={algo.parameters} values={params} onChange={setParams} idPrefix="dl-param" />
              </fieldset>
            ) : mod && mod.algorithms.length ? (
              <p className="text-sm text-slate-600">Choose a specific algorithm to set its parameters; with the module default every parameter keeps its documented default.</p>
            ) : null}
            <div>
              <label htmlFor="dl-constraints" className={labelCls}>Constraints (JSON object, optional)</label>
              <textarea id="dl-constraints" rows={2} className={`${inputCls} font-mono`} value={constraints} onChange={(e) => setConstraints(e.target.value)} placeholder="{}" />
            </div>
            {mod?.requires_human_approval ? (
              <Notice tone="approval" title="Human approval required">
                <p>
                  This module proposes interventions or experiments. Its output is advisory: acting on it in the real world needs separate, explicit human approval. The
                  submission is recorded in the audit log under your name.
                </p>
                <label htmlFor="dl-ack" className="mt-2 flex items-start gap-2">
                  <input id="dl-ack" type="checkbox" className="mt-0.5 h-4 w-4 accent-violet-700" checked={ack} onChange={(e) => setAck(e.target.checked)} />
                  <span>
                    I, <strong>{me.data?.name ?? "the current user"}</strong>, understand that results are proposals and approve running this analysis.
                  </span>
                </label>
              </Notice>
            ) : null}
            {formErrors.length ? (
              <div role="alert" className="rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-900">
                <ul className="list-disc pl-5">
                  {formErrors.map((x) => (
                    <li key={x}>{x}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            <div className="flex flex-wrap items-center gap-2">
              <button type="submit" className={btn.primary} disabled={!dataset || !mod || !runnable || submitting || !!active || (mod.requires_human_approval && !ack)}>
                {submitting ? "Submitting…" : active ? "Running…" : "Run discovery"}
              </button>
              {active ? (
                <button type="button" className={btn.danger} onClick={cancel}>
                  Cancel run
                </button>
              ) : null}
              {!mod || !dataset ? <span className="text-sm text-slate-600">Choose a dataset and a runnable module.</span> : null}
            </div>
          </div>
        </Card>
      </form>

      <div className="mt-6 space-y-4" aria-live="polite">
        <ErrorBox error={error} title="Run request failed" />
        {run ? (
          <Card title="Run" id="dl-run">
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <RunStatusBadge status={run.status} />
              <Link href={`/runs/${run.id}`} className="font-mono text-xs text-teal-800 underline">
                {run.id}
              </Link>
              {mode ? <span className="text-xs text-slate-500">progress via {mode === "sse" ? "server-sent events" : "polling"}</span> : null}
            </div>
            {active ? (
              <div className="mt-3 space-y-1">
                <ProgressBar value={progress?.progress ?? run.progress} label="Run progress" />
                <p className="text-sm text-slate-700">{progress?.message || run.message || "Waiting for progress…"}</p>
              </div>
            ) : null}
          </Card>
        ) : null}
        {run?.result ? (
          <>
            <EpistemicLegend compact />
            <RunResult result={run.result} />
          </>
        ) : null}
      </div>
    </>
  );
}

export default function DiscoveryPage() {
  return (
    <>
      <PageHeader
        title="Discovery Lab"
        description="Run a discovery module on a dataset. Results are candidate claims with an explicit epistemic status, assumptions, evidence and limitations; inconclusive runs are reported as such."
      />
      <Suspense fallback={<Loading />}>
        <DiscoveryLab />
      </Suspense>
    </>
  );
}
