"use client";

import { useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import { ApiError } from "@/lib/errors";
import { btn, Card, ErrorBox, inputCls, JsonView, KeyValue, labelCls, Loading, ModuleStatusBadge, Notice, PageHeader } from "@/components/ui";

function Avail({ ok, yes, no }: { ok: boolean; yes: string; no: string }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium ${ok ? "border-emerald-400 bg-emerald-50 text-emerald-900" : "border-slate-300 bg-slate-100 text-slate-800"}`}>
      <span aria-hidden="true" className={`inline-block h-2 w-2 rounded-full ${ok ? "bg-emerald-600" : "bg-slate-500"}`} />
      {ok ? yes : no}
    </span>
  );
}

function Literature({ enabled, reason, providers }: { enabled: boolean; reason?: string; providers: string[] }) {
  const [q, setQ] = useState("");
  const [provider, setProvider] = useState(providers[0] ?? "openalex");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [res, setRes] = useState<unknown>(null);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setRes(null);
    try {
      setRes(await api.literature(q, provider));
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="space-y-3">
      {!enabled ? (
        <Notice tone="warning" title="Literature search is disabled">
          {(reason ?? "network connectors are not enabled on the server").replace(/\.?$/, ".")} Without it the platform makes no network requests; searches return HTTP 424.
        </Notice>
      ) : null}
      <form onSubmit={submit} className="flex flex-wrap items-end gap-3" aria-label="Literature search">
        <div className="min-w-64 flex-1">
          <label htmlFor="lit-q" className={labelCls}>Query</label>
          <input id="lit-q" className={inputCls} value={q} onChange={(e) => setQ(e.target.value)} minLength={2} required disabled={!enabled} />
        </div>
        <div>
          <label htmlFor="lit-p" className={labelCls}>Provider</label>
          <select id="lit-p" className={inputCls} value={provider} onChange={(e) => setProvider(e.target.value)} disabled={!enabled}>
            {providers.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </select>
        </div>
        <button type="submit" className={btn.primary} disabled={!enabled || busy || q.trim().length < 2} aria-describedby={!enabled ? "lit-disabled" : undefined}>
          {busy ? "Searching…" : "Search"}
        </button>
        {!enabled ? (
          <span id="lit-disabled" className="text-xs text-slate-600">
            Disabled: enable network connectors on the server.
          </span>
        ) : null}
      </form>
      {error ? <ErrorBox error={error} title={error instanceof ApiError && error.status === 424 ? "Dependency unavailable" : "Search failed"} /> : null}
      {res ? <JsonView value={res} /> : null}
    </div>
  );
}

export default function IntegrationsPage() {
  const status = useApi(() => api.systemStatus(), []);
  const unde = useApi(() => api.undeStatus(), []);
  const fm = useApi(() => api.foundationModels(), []);
  const s = status.data;
  const u = unde.data ?? s?.integrations.unde;

  return (
    <>
      <PageHeader title="Integrations" description="External systems the platform can use. Each shows its real configuration state as reported by the server; disabled integrations are not simulated." />
      {status.loading ? <Loading /> : null}
      <ErrorBox error={status.error} />
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="UNDE (network dynamics engine)" id="int-unde">
          {u ? (
            <div className="space-y-3 text-sm">
              <Avail ok={u.available} yes="connected" no="not configured" />
              {!u.available ? (
                <Notice>
                  UNDE is not configured, so the Simulation Lab uses USDE&apos;s local reference simulators instead. {u.error ? <span className="block text-xs">Server: {u.error}</span> : null}
                </Notice>
              ) : null}
              <KeyValue items={[["Contract", u.contract ?? "—"], ["Transport", u.transport ?? "none"]]} />
              {u.capabilities ? (
                <div>
                  <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-600">Capabilities</h3>
                  <ul className="grid grid-cols-1 gap-x-4 gap-y-0.5 sm:grid-cols-2">
                    {Object.entries(u.capabilities).map(([k, v]) => (
                      <li key={k} className="flex items-center gap-1.5 text-xs">
                        <span aria-hidden="true">{v ? "✓" : "✗"}</span>
                        <span className={v ? "text-slate-900" : "text-slate-600"}>{k.replace(/_/g, " ")}</span>
                        <span className="sr-only">{v ? "available" : "not available"}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </div>
          ) : unde.error ? (
            <ErrorBox error={unde.error} />
          ) : (
            <Loading />
          )}
        </Card>
        <Card title="External LLM" id="int-llm">
          {s ? (
            <div className="space-y-3 text-sm">
              <Avail ok={s.integrations.llm.available} yes="available" no="not enabled" />
              <KeyValue
                items={[
                  ["Allowed", s.integrations.llm.allowed ? "yes" : "no"],
                  ["Provider", s.integrations.llm.provider ?? "none"],
                  ["Reason", s.integrations.llm.reason ?? "—"],
                ]}
              />
              <p className="text-xs text-slate-600">USDE does not need an LLM: all discovery modules are statistical or symbolic algorithms. When enabled, an LLM may only draft text, never produce claims.</p>
            </div>
          ) : null}
        </Card>
        <Card title="Literature search" id="int-lit">
          {s ? <Literature enabled={s.integrations.literature.enabled} reason={s.integrations.literature.reason} providers={s.integrations.literature.providers} /> : null}
        </Card>
        <Card title="Foundation models" id="int-fm">
          {fm.loading ? (
            <Loading />
          ) : fm.error ? (
            <ErrorBox error={fm.error} />
          ) : (
            <ul className="space-y-3">
              {(fm.data?.items ?? []).map((m) => (
                <li key={m.id} className="rounded-md border border-slate-200 p-3 text-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-slate-900">{m.name}</span>
                    <ModuleStatusBadge status={m.status} />
                  </div>
                  <p className="mt-1 text-xs text-slate-600">
                    {m.modality} · {m.tasks.join(", ")} · package <span className="font-mono">{m.package}</span> {m.package_installed ? "installed" : "not installed"}
                  </p>
                  {m.reason ? <p className="mt-1 text-xs text-slate-700">{m.reason}</p> : null}
                  {m.notes ? <p className="text-xs text-slate-600">{m.notes}</p> : null}
                  <button type="button" className={`${btn.small} mt-2`} disabled title={`Cannot be used: ${m.status}`}>
                    Use model (unavailable: {m.status})
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </>
  );
}
