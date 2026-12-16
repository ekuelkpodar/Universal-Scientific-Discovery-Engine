"use client";

import Link from "next/link";
import { useMemo, useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { titleCase } from "@/lib/format";
import type { JsonRecord, SimModel, SimResult } from "@/lib/types";
import { btn, Card, Collapsible, ErrorBox, hintCls, inputCls, JsonView, KeyValue, labelCls, List, Loading, PageHeader } from "@/components/ui";
import { XYChart, type XYSeries } from "@/components/charts/XYChart";
import { NetworkGraph } from "@/components/charts/NetworkGraph";

function SimChart({ res }: { res: SimResult }) {
  const cols = res.data.columns.map(String);
  const rows = res.data.data;
  const numeric = cols.filter((_, j) => rows.length > 0 && rows.every((r) => typeof r[j] === "number" || r[j] === null));
  const isEdgeList = cols.includes("source") && cols.includes("target");
  const [xCol, setXCol] = useState(cols.includes("t") ? "t" : numeric[0] ?? cols[0]);
  const defaultY = numeric.filter((c) => c !== xCol && c !== "replicate").slice(0, 6);
  const [yCols, setYCols] = useState<string[]>(defaultY);

  const xi = cols.indexOf(xCol);
  const series: XYSeries[] = yCols.map((c) => {
    const yi = cols.indexOf(c);
    return { name: c, x: rows.map((r) => Number(r[xi])), y: rows.map((r) => (r[yi] === null ? NaN : Number(r[yi]))), mode: "line" as const };
  });

  if (isEdgeList) {
    const si = cols.indexOf("source");
    const ti = cols.indexOf("target");
    const ids = new Set<string>();
    const edges = rows.slice(0, 2000).map((r) => {
      ids.add(String(r[si]));
      ids.add(String(r[ti]));
      return { source: String(r[si]), target: String(r[ti]) };
    });
    return (
      <div>
        <p className="mb-2 text-sm text-slate-700">
          Edge list with {res.n_rows} edges{rows.length < res.n_rows ? ` (${rows.length} returned by the API)` : ""}; drawing {edges.length} edges between {ids.size} nodes.
        </p>
        <NetworkGraph nodes={[...ids].map((id) => ({ id, radius: 4 }))} edges={edges} height={460} ariaLabel={`Simulated network from ${res.model}`} showLabels={false} />
      </div>
    );
  }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-start gap-4">
        <div>
          <label htmlFor="sim-x" className={labelCls}>x axis</label>
          <select id="sim-x" className={inputCls} value={xCol} onChange={(e) => setXCol(e.target.value)}>
            {numeric.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
        <fieldset>
          <legend className={labelCls}>Series (one shared y axis)</legend>
          <div className="mt-1 flex max-w-xl flex-wrap gap-x-3 gap-y-1">
            {numeric
              .filter((c) => c !== xCol)
              .slice(0, 40)
              .map((c) => (
                <label key={c} htmlFor={`sim-y-${c}`} className="inline-flex items-center gap-1 text-sm">
                  <input id={`sim-y-${c}`} type="checkbox" className="h-4 w-4 accent-teal-700" checked={yCols.includes(c)} onChange={(e) => setYCols(e.target.checked ? [...yCols, c] : yCols.filter((y) => y !== c))} />
                  <span className="font-mono">{c}</span>
                </label>
              ))}
          </div>
          {yCols.length > 8 ? <p className={hintCls}>More than 8 series share a grey colour; select fewer to tell them apart.</p> : null}
        </fieldset>
      </div>
      {series.length ? (
        <XYChart series={series} xLabel={xCol} yLabel={yCols.length === 1 ? yCols[0] : "value"} ariaLabel={`Simulated trajectories of ${res.model}`} height={340} />
      ) : (
        <p className="text-sm text-slate-600">Select at least one series.</p>
      )}
      <p className="text-xs text-slate-600">
        {res.n_rows} rows simulated; {rows.length} rows returned for plotting{rows.length < res.n_rows ? " (the API down-samples long outputs)" : ""}.
      </p>
    </div>
  );
}

function SimForm({ model, onResult }: { model: SimModel; onResult: (r: SimResult) => void }) {
  const ic = (model.initial_conditions as { defaults?: Record<string, number> }).defaults ?? {};
  const [params, setParams] = useState<Record<string, string>>(Object.fromEntries(Object.entries(model.parameters).map(([k, p]) => [k, String(p.default)])));
  const [initial, setInitial] = useState<Record<string, string>>(Object.fromEntries(Object.entries(ic).map(([k, v]) => [k, String(v)])));
  const [tMax, setTMax] = useState(String(model.default_t_max));
  const [nPoints, setNPoints] = useState("500");
  const [seed, setSeed] = useState("0");
  const [options, setOptions] = useState("");
  const [save, setSave] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    let opts: JsonRecord = {};
    if (options.trim()) {
      try {
        opts = JSON.parse(options);
      } catch {
        setError(new Error("Options must be a JSON object."));
        return;
      }
    }
    const num = (o: Record<string, string>) => Object.fromEntries(Object.entries(o).filter(([, v]) => v.trim() !== "").map(([k, v]) => [k, Number(v)]));
    setBusy(true);
    try {
      const res = await api.simulate({
        model: model.id,
        params: num(params),
        initial: num(initial),
        t_max: tMax.trim() ? Number(tMax) : null,
        n_points: Number(nPoints) || 500,
        seed: Number(seed) || 0,
        options: opts,
        save_as_dataset: save,
      });
      onResult(res);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="space-y-4" aria-label={`Simulate ${model.name}`}>
      <fieldset>
        <legend className="mb-2 text-sm font-semibold text-slate-800">Parameters</legend>
        <div className="grid gap-3 sm:grid-cols-2">
          {Object.entries(model.parameters).map(([k, p]) => (
            <div key={k}>
              <label htmlFor={`sim-p-${k}`} className={labelCls}>
                <span className="font-mono">{k}</span> {p.unit ? <span className="font-normal text-slate-500">[{p.unit}]</span> : null}
              </label>
              <input
                id={`sim-p-${k}`}
                type="number"
                step={p.integer ? 1 : "any"}
                min={p.min}
                max={p.max}
                className={inputCls}
                value={params[k] ?? ""}
                onChange={(e) => setParams({ ...params, [k]: e.target.value })}
              />
              <p className={hintCls}>
                {p.description}
                {p.min !== undefined || p.max !== undefined ? ` · valid [${p.min ?? "−∞"}, ${p.max ?? "∞"}]` : ""}
              </p>
            </div>
          ))}
          {Object.keys(model.parameters).length === 0 ? <p className="text-sm text-slate-600">No parameters.</p> : null}
        </div>
      </fieldset>
      {Object.keys(ic).length ? (
        <fieldset>
          <legend className="mb-2 text-sm font-semibold text-slate-800">Initial conditions</legend>
          <div className="grid gap-3 sm:grid-cols-3">
            {Object.keys(ic).map((k) => (
              <div key={k}>
                <label htmlFor={`sim-ic-${k}`} className={labelCls}>
                  <span className="font-mono">{k}(0)</span>
                </label>
                <input id={`sim-ic-${k}`} type="number" step="any" className={inputCls} value={initial[k] ?? ""} onChange={(e) => setInitial({ ...initial, [k]: e.target.value })} />
              </div>
            ))}
          </div>
        </fieldset>
      ) : null}
      <div className="grid gap-3 sm:grid-cols-3">
        <div>
          <label htmlFor="sim-tmax" className={labelCls}>t_max</label>
          <input id="sim-tmax" type="number" step="any" className={inputCls} value={tMax} onChange={(e) => setTMax(e.target.value)} />
        </div>
        <div>
          <label htmlFor="sim-n" className={labelCls}>n_points</label>
          <input id="sim-n" type="number" min={2} max={200000} step={1} className={inputCls} value={nPoints} onChange={(e) => setNPoints(e.target.value)} />
        </div>
        <div>
          <label htmlFor="sim-seed" className={labelCls}>Seed</label>
          <input id="sim-seed" type="number" step={1} className={inputCls} value={seed} onChange={(e) => setSeed(e.target.value)} />
        </div>
      </div>
      <div>
        <label htmlFor="sim-opts" className={labelCls}>Options (JSON object)</label>
        <input id="sim-opts" className={`${inputCls} font-mono`} value={options} onChange={(e) => setOptions(e.target.value)} placeholder="{}" aria-describedby="sim-opts-hint" />
        <p id="sim-opts-hint" className={hintCls}>
          {Object.keys(model.options ?? {}).length ? Object.entries(model.options).map(([k, v]) => `${k}: ${v}`).join(" · ") : "This model documents no options."}
        </p>
      </div>
      <label htmlFor="sim-save" className="flex items-center gap-2 text-sm text-slate-800">
        <input id="sim-save" type="checkbox" className="h-4 w-4 accent-teal-700" checked={save} onChange={(e) => setSave(e.target.checked)} />
        Save the output as a dataset (labelled as simulated)
      </label>
      <ErrorBox error={error} title="Simulation failed" />
      <button type="submit" className={btn.primary} disabled={busy}>
        {busy ? "Simulating…" : "Run simulation"}
      </button>
    </form>
  );
}

function PomForm() {
  const [spec, setSpec] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<JsonRecord | null>(null);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setResult(null);
    let parsed: unknown;
    try {
      parsed = JSON.parse(spec);
    } catch {
      setError(new Error("The experiment specification is not valid JSON."));
      return;
    }
    setBusy(true);
    try {
      setResult(await api.pomExperiment(parsed));
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={submit} className="space-y-3" aria-label="Pattern-oriented modelling experiment">
      <p className="text-sm text-slate-700">
        Pattern-oriented modelling compares candidate mechanisms against several observed patterns: rejection-ABC calibration on one pattern set and independent
        validation on a disjoint set. Provide a <span className="font-mono">POMExperimentSpec</span> as JSON (candidates, calibration and validation patterns, and
        either <span className="font-mono">observed_dataset_id</span> or observed pattern values). See <span className="font-mono">src/usde/pattern_oriented_modeling/specs.py</span>.
      </p>
      <div>
        <label htmlFor="pom-spec" className={labelCls}>Experiment specification (JSON)</label>
        <textarea id="pom-spec" rows={10} className={`${inputCls} font-mono text-xs`} value={spec} onChange={(e) => setSpec(e.target.value)} required />
      </div>
      <ErrorBox error={error} title="POM experiment failed" />
      <button type="submit" className={btn.primary} disabled={busy || !spec.trim()}>
        {busy ? "Running (this can take a while)…" : "Run POM experiment"}
      </button>
      {result ? (
        <div>
          <p className="mb-1 text-sm font-medium text-slate-800">Result {String(result.id ?? "")}</p>
          <JsonView value={result} maxHeight="32rem" />
        </div>
      ) : null}
    </form>
  );
}

export default function SimulationPage() {
  const models = useApi(() => api.simModels(), []);
  const [modelId, setModelId] = useState("");
  const [result, setResult] = useState<SimResult | null>(null);
  const families = useMemo(() => {
    const m = new Map<string, SimModel[]>();
    for (const x of models.data?.items ?? []) m.set(x.family, [...(m.get(x.family) ?? []), x]);
    return [...m.entries()];
  }, [models.data]);
  const model = models.data?.items.find((m) => m.id === modelId);

  return (
    <>
      <PageHeader title="Simulation Lab" description="Local reference simulators with documented formulation, assumptions, valid parameter ranges and solver. Simulated data are labelled as such when saved." />
      {models.loading ? <Loading /> : null}
      <ErrorBox error={models.error} />
      <div className="grid gap-6 xl:grid-cols-4">
        <Card title={`Models (${models.data?.items.length ?? "…"})`} id="sim-models">
          <nav aria-label="Simulation models" className="max-h-[40rem] space-y-3 overflow-y-auto">
            {families.map(([fam, items]) => (
              <div key={fam}>
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">{titleCase(fam)}</h3>
                <ul className="mt-1 space-y-0.5">
                  {items.map((m) => (
                    <li key={m.id}>
                      <button
                        type="button"
                        aria-pressed={m.id === modelId}
                        onClick={() => {
                          setModelId(m.id);
                          setResult(null);
                        }}
                        className={`w-full rounded px-2 py-1 text-left text-sm ${m.id === modelId ? "bg-teal-700 text-white" : "text-slate-800 hover:bg-slate-100"}`}
                      >
                        {m.name}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </nav>
        </Card>
        <div className="space-y-6 xl:col-span-3">
          {model ? (
            <>
              <Card title={model.name} id="sim-model">
                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="space-y-2 text-sm">
                    <p className="overflow-x-auto rounded bg-slate-50 p-2 font-mono text-xs text-slate-800">{model.formulation}</p>
                    <p className="text-slate-700">{model.interpretation}</p>
                    <KeyValue
                      items={[
                        ["State variables", model.state_variables.join(", ") || "—"],
                        ["Solver", model.solver],
                        ["Output", model.output_format],
                        ["Boundary", model.boundary_conditions],
                      ]}
                    />
                  </div>
                  <div className="space-y-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">Assumptions</h3>
                    <List items={model.assumptions} />
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">Numerical limitations</h3>
                    <List items={model.numerical_limitations} />
                    <Collapsible summary="Expected behaviours, references, supported modules">
                      <List items={model.expected_behaviours} />
                      <div className="mt-2">
                        <List items={model.references} empty="No references." />
                      </div>
                      <p className="mt-2 text-xs text-slate-600">Discovery modules: {model.supported_discovery_modules.join(", ") || "—"}</p>
                    </Collapsible>
                  </div>
                </div>
              </Card>
              <Card title="Run" id="sim-run">
                <SimForm key={model.id} model={model} onResult={setResult} />
              </Card>
            </>
          ) : (
            <Card id="sim-empty">
              <p className="text-sm text-slate-600">Choose a model on the left to see its formulation and run it.</p>
            </Card>
          )}
          {result ? (
            <Card title={`Output of ${result.model}`} id="sim-result">
              {result.dataset_id ? (
                <p role="status" className="mb-3 rounded-md border border-emerald-300 bg-emerald-50 p-2 text-sm text-emerald-950">
                  Saved as dataset <Link href={`/datasets/${result.dataset_id}`} className="font-mono underline">{result.dataset_id}</Link> ·{" "}
                  <Link href={`/discovery?dataset=${result.dataset_id}`} className="underline">analyse it</Link>
                </p>
              ) : null}
              <SimChart key={`${result.model}-${result.n_rows}-${result.dataset_id ?? ""}`} res={result} />
            </Card>
          ) : null}
          <Card title="Pattern-oriented modelling experiment" id="sim-pom">
            <PomForm />
          </Card>
        </div>
      </div>
    </>
  );
}
