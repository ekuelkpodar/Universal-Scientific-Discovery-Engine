/**
 * Typed client for the USDE REST API (`/api/v1`).
 *
 * Every number the UI shows comes through here; nothing is synthesised on the client.
 */
import { getApiUrl, getToken } from "./config";
import { ApiError, networkError, parseApiError, parseSseBlock } from "./errors";
import type {
  BenchmarkReport,
  Benchmark,
  Claim,
  ClaimDetail,
  Dataset,
  DatasetPreview,
  DatasetProfile,
  Demo,
  DiscoveryRequest,
  EpistemicStatus,
  ExportResult,
  FoundationModel,
  Health,
  Hypothesis,
  KnowledgeGraph,
  Me,
  ModuleDescriptor,
  ModuleList,
  Page,
  Report,
  Run,
  RunSummary,
  SimModel,
  SimResult,
  SystemStatus,
  UndeStatus,
  WorkflowRun,
  WorkflowSpec,
  WorkflowTemplates,
  JsonRecord,
} from "./types";

export { ApiError };

const PREFIX = "/api/v1";

type Query = Record<string, string | number | boolean | null | undefined>;

export function buildUrl(path: string, query?: Query): string {
  const base = getApiUrl();
  const url = new URL(base + (path.startsWith("/api/") ? path : PREFIX + path));
  if (query) {
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
    }
  }
  return url.toString();
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export interface RequestOptions {
  method?: string;
  query?: Query;
  json?: unknown;
  body?: BodyInit;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

async function rawRequest(path: string, opts: RequestOptions = {}): Promise<Response> {
  const headers: Record<string, string> = { Accept: "application/json", ...authHeaders(), ...(opts.headers ?? {}) };
  let body = opts.body;
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.json);
  }
  const url = buildUrl(path, opts.query);
  let resp: Response;
  try {
    resp = await fetch(url, { method: opts.method ?? (body !== undefined ? "POST" : "GET"), headers, body, signal: opts.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw networkError(getApiUrl(), err);
  }
  if (!resp.ok) {
    const text = await resp.text().catch(() => "");
    throw parseApiError(resp.status, text, resp.headers.get("X-Request-ID"));
  }
  return resp;
}

export async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const resp = await rawRequest(path, opts);
  if (resp.status === 204) return undefined as T;
  return (await resp.json()) as T;
}

/** Download a file through the API (works with bearer tokens, unlike a plain link). */
export async function downloadFile(path: string, fallbackName: string, query?: Query): Promise<void> {
  const resp = await rawRequest(path, { query, headers: { Accept: "*/*" } });
  const disposition = resp.headers.get("Content-Disposition") ?? "";
  const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition);
  const name = match ? decodeURIComponent(match[1]) : fallbackName;
  const blob = await resp.blob();
  const href = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = href;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(href), 10_000);
}

export interface ProgressEvent {
  status: string;
  progress: number | null;
  message: string | null;
}

/**
 * Follow a run's progress through server-sent events (`GET /runs/{id}/events`), read with fetch so the
 * bearer token can be sent. Resolves with the final status; rejects if the stream cannot be opened
 * (callers then fall back to polling).
 */
export async function streamRunEvents(runId: string, onProgress: (e: ProgressEvent) => void, signal: AbortSignal): Promise<string> {
  const resp = await rawRequest(`/runs/${encodeURIComponent(runId)}/events`, { headers: { Accept: "text/event-stream" }, signal });
  if (!resp.body) throw new Error("streaming not supported");
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalStatus = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.search(/\r?\n\r?\n/)) !== -1) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx).replace(/^\r?\n\r?\n/, "");
      const ev = parseSseBlock(block);
      if (!ev) continue;
      const data = (ev.data ?? {}) as Partial<ProgressEvent>;
      if (ev.event === "progress") {
        onProgress({ status: String(data.status ?? ""), progress: data.progress ?? null, message: data.message ?? null });
      } else if (ev.event === "done") {
        finalStatus = String(data.status ?? "");
        await reader.cancel().catch(() => undefined);
        return finalStatus;
      }
    }
  }
  if (!finalStatus) throw new Error("event stream ended without a final status");
  return finalStatus;
}

// ------------------------------------------------------------------ endpoint helpers
const enc = encodeURIComponent;

export const api = {
  health: () => request<Health>("/health"),
  systemStatus: () => request<SystemStatus>("/system/status"),
  me: () => request<Me>("/me"),

  datasets: (limit = 50, offset = 0) => request<Page<Dataset>>("/datasets", { query: { limit, offset } }),
  dataset: (id: string) => request<Dataset>(`/datasets/${enc(id)}`),
  datasetProfile: (id: string) => request<DatasetProfile>(`/datasets/${enc(id)}/profile`),
  datasetPreview: (id: string, rows = 50, offset = 0) => request<DatasetPreview>(`/datasets/${enc(id)}/preview`, { query: { rows, offset } }),
  demos: () => request<{ items: Demo[] }>("/datasets/demos"),
  loadDemo: (name: string) => request<Dataset>(`/datasets/demos/${enc(name)}`, { method: "POST" }),
  uploadDataset: (form: FormData) => request<Dataset>("/datasets", { method: "POST", body: form }),

  modules: () => request<ModuleList>("/modules"),
  module: (id: string) => request<ModuleDescriptor>(`/modules/${enc(id)}`),
  runModule: (id: string, body: DiscoveryRequest, opts: { wait?: boolean; idempotencyKey?: string } = {}) =>
    request<Run>(`/modules/${enc(id)}/run`, {
      json: body,
      query: { wait: opts.wait ? "true" : undefined },
      headers: opts.idempotencyKey ? { "Idempotency-Key": opts.idempotencyKey } : undefined,
    }),

  runs: (q: { limit?: number; offset?: number; status?: string } = {}) =>
    request<Page<RunSummary>>("/runs", { query: { limit: q.limit ?? 50, offset: q.offset ?? 0, status: q.status } }),
  run: (id: string) => request<Run>(`/runs/${enc(id)}`),
  cancelRun: (id: string) => request<{ run_id: string; cancellation_requested: boolean }>(`/runs/${enc(id)}/cancel`, { method: "POST" }),

  claims: (limit = 50, offset = 0) => request<Page<Claim>>("/claims", { query: { limit, offset } }),
  claim: (id: string) => request<ClaimDetail>(`/claims/${enc(id)}`),
  setClaimStatus: (id: string, body: StatusChangeBody) => request<JsonRecord>(`/claims/${enc(id)}/status`, { json: body }),
  hypotheses: (limit = 50, offset = 0) => request<Page<Hypothesis>>("/hypotheses", { query: { limit, offset } }),
  hypothesis: (id: string) => request<Hypothesis>(`/hypotheses/${enc(id)}`),
  setHypothesisStatus: (id: string, body: StatusChangeBody) => request<Hypothesis>(`/hypotheses/${enc(id)}/status`, { json: body }),

  knowledgeGraph: (limit = 2000) => request<KnowledgeGraph>("/knowledge-graph", { query: { limit } }),

  workflowTemplates: () => request<WorkflowTemplates>("/workflows/templates"),
  workflows: (limit = 50, offset = 0) => request<Page<WorkflowSpec>>("/workflows", { query: { limit, offset } }),
  workflow: (id: string) => request<WorkflowSpec>(`/workflows/${enc(id)}`),
  workflowYaml: (id: string) => request<{ yaml: string }>(`/workflows/${enc(id)}`, { query: { format: "yaml" } }),
  saveWorkflowFromTemplate: (template: string, target?: string, timeVariable?: string) =>
    request<WorkflowSpec>("/workflows", { json: { template, target: target || null, time_variable: timeVariable || null } }),
  saveWorkflowJson: (spec: unknown) => request<WorkflowSpec>("/workflows", { json: spec }),
  saveWorkflowYaml: (yaml: string) => request<WorkflowSpec>("/workflows", { method: "POST", body: yaml, headers: { "Content-Type": "application/yaml" } }),
  executeWorkflow: (id: string, body: { dataset_id: string; wait?: boolean; seed?: number; resume_run_id?: string }) =>
    request<WorkflowRun | { id: string; status: string }>(`/workflows/${enc(id)}/execute`, { json: body }),
  workflowRuns: (limit = 50, offset = 0) => request<Page<WorkflowRun>>("/workflow-runs", { query: { limit, offset } }),
  workflowRun: (id: string) => request<WorkflowRun>(`/workflow-runs/${enc(id)}`),
  approveWorkflowNode: (id: string, nodeId: string, resume = false) =>
    request<WorkflowRun>(`/workflow-runs/${enc(id)}/approve`, { json: { node_id: nodeId, resume } }),

  simModels: () => request<{ items: SimModel[] }>("/simulations/models"),
  simModel: (id: string) => request<SimModel>(`/simulations/models/${enc(id)}`),
  simulate: (body: JsonRecord) => request<SimResult>("/simulations/run", { json: body }),
  pomExperiment: (spec: unknown) => request<JsonRecord>("/pom/experiments", { json: spec }),

  undeStatus: () => request<UndeStatus>("/integrations/unde/status"),
  undeModels: () => request<{ items: JsonRecord[] }>("/integrations/unde/models"),
  foundationModels: () => request<{ items: FoundationModel[] }>("/foundation-models"),
  literature: (q: string, provider?: string) => request<JsonRecord>("/literature/search", { query: { q, provider } }),
  domains: () => request<{ items: JsonRecord[] }>("/domains"),

  benchmarks: () => request<{ items: Benchmark[]; latest: BenchmarkReport[] }>("/benchmarks"),
  runBenchmarks: (body: { benchmark_ids: string[] | null; seeds?: number[]; quick?: boolean }) =>
    request<BenchmarkReport>("/benchmarks/run", { json: body }),

  reports: (limit = 50, offset = 0) => request<Page<Report>>("/reports", { query: { limit, offset } }),
  report: (id: string) => request<Report>(`/reports/${enc(id)}`),
  createReport: (body: { run_ids: string[]; title?: string }) => request<Report>("/reports", { json: body }),
  createExport: (body: { run_ids: string[]; title?: string; include_raw_data?: boolean; authorised_by?: string | null }) =>
    request<ExportResult>("/exports", { json: body }),
};

export interface StatusChangeBody {
  status: EpistemicStatus;
  reason: string;
  evidence_run_id?: string | null;
  supports?: boolean | null;
}

/**
 * Count the items of a paginated list. The API's `count` is the size of the returned page, so this
 * fetches with the maximum page size and reports whether the count is capped.
 */
export async function countItems(path: string, cap = 500): Promise<{ n: number; capped: boolean }> {
  const page = await request<Page<unknown>>(path, { query: { limit: cap, offset: 0 } });
  return { n: page.count, capped: page.count >= cap };
}
