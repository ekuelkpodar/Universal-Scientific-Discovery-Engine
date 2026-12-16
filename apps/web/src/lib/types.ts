/**
 * Types of USDE API responses, derived from real responses of the running API
 * (src/usde/api/app.py, src/usde/core/contracts.py). Free-form payloads stay `unknown`/records.
 */

export type JsonRecord = Record<string, unknown>;

export interface Page<T> {
  items: T[];
  limit: number;
  offset: number;
  /** Number of items in this page (not the total). */
  count: number;
  /** True when at least one more item exists after this page (API >= 0.1.1). */
  has_more?: boolean;
  /** Offset of the next page, or null on the last page (API >= 0.1.1). */
  next_offset?: number | null;
}

export type ModuleStatus = "operational" | "experimental" | "partial" | "planned" | "unavailable";
export type RunStatus = "queued" | "running" | "succeeded" | "inconclusive" | "failed" | "cancelled";

export const EPISTEMIC_STATUSES = [
  "proposed",
  "observed",
  "statistically_supported",
  "model_supported",
  "mechanistically_plausible",
  "causally_supported_under_assumptions",
  "independently_validated",
  "reproduced",
  "contradicted",
  "falsified",
  "unresolved",
  "superseded",
] as const;
export type EpistemicStatus = (typeof EPISTEMIC_STATUSES)[number];

// ------------------------------------------------------------------ system
export interface Health {
  status: string;
  version: string;
}

export interface UndeStatus {
  contract?: string;
  available: boolean;
  transport: string | null;
  error?: string | null;
  capabilities?: Record<string, boolean>;
  [key: string]: unknown;
}

export interface LlmStatus {
  allowed: boolean;
  provider: string | null;
  available: boolean;
  reason?: string;
  [key: string]: unknown;
}

export interface LiteratureStatus {
  enabled: boolean;
  providers: string[];
  reason?: string;
}

export interface FoundationModel {
  id: string;
  name: string;
  modality: string;
  tasks: string[];
  package: string;
  package_installed: boolean;
  status: ModuleStatus;
  reason?: string;
  notes?: string;
  references?: string[];
}

export interface SystemStatus {
  version: string;
  source_version: string | null;
  environment: Record<string, string | number>;
  modules: Partial<Record<ModuleStatus, number>>;
  database: string;
  auth_required: boolean;
  integrations: {
    unde: UndeStatus;
    llm: LlmStatus;
    literature: LiteratureStatus;
    foundation_models: FoundationModel[];
  };
}

export interface Me {
  name: string;
  role: string;
}

export interface Project {
  id: string;
  name: string;
  description?: string;
  domain?: string;
  research_question?: string;
  owner?: string;
  created_at?: string;
  [key: string]: unknown;
}

// ------------------------------------------------------------------ datasets
export interface Feature {
  name: string;
  dtype: string;
  unit: string | null;
  description: string;
  role: string;
  measurement_uncertainty: number | null;
}

export interface Dataset {
  id: string;
  name: string;
  version: number;
  parent_id: string | null;
  domain: string;
  modality: string;
  features: Feature[];
  time_column: string | null;
  coordinate_columns: string[];
  source_format: string;
  source_filename: string | null;
  content_sha256: string;
  n_rows: number;
  n_columns: number;
  license: string | null;
  access: string;
  project_id: string;
  provenance: JsonRecord;
  is_demo: boolean;
  created_at: string;
  description: string;
  [key: string]: unknown;
}

export interface Demo {
  id: string;
  description: string;
  domain: string;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  n_missing: number;
  missing_fraction: number;
  n_unique: number;
  kind: string;
  mean?: number;
  std?: number;
  min?: number | string;
  q25?: number;
  median?: number;
  q75?: number;
  max?: number | string;
  skewness?: number;
  n_iqr_outliers?: number;
  is_constant?: boolean;
  histogram?: { counts: number[]; edges: number[] };
  top_values?: unknown;
  [key: string]: unknown;
}

export interface DatasetProfile {
  n_rows: number;
  n_columns: number;
  n_duplicate_rows: number;
  columns: ColumnProfile[];
  correlation?: { columns: string[]; matrix: (number | null)[][] };
  time?: JsonRecord;
  warnings: string[];
  memory_bytes?: number;
  units?: Record<string, string>;
  [key: string]: unknown;
}

export interface DatasetPreview {
  columns: string[];
  n_rows: number;
  offset: number;
  rows: unknown[][];
}

// ------------------------------------------------------------------ modules
export interface ParameterSpec {
  type?: string;
  default?: unknown;
  description?: string;
  required?: boolean;
  choices?: unknown[];
  enum?: unknown[];
  [key: string]: unknown;
}

export interface AlgorithmSpec {
  id: string;
  name: string;
  description: string;
  status: ModuleStatus;
  version: string;
  requires: string[];
  references: string[];
  parameters: Record<string, ParameterSpec>;
  limitations: string[];
}

export interface ModuleDescriptor {
  id: string;
  number: number;
  name: string;
  category: string;
  category_title?: string;
  description: string;
  status: ModuleStatus;
  modalities: string[];
  algorithms: AlgorithmSpec[];
  available_algorithms?: string[];
  input_schema: Record<string, unknown>;
  output_claim_types: string[];
  validation_methodology: string;
  limitations: string[];
  references: string[];
  resources: JsonRecord;
  visualizations: string[];
  requires_human_approval: boolean;
}

export interface ModuleList {
  items: ModuleDescriptor[];
  summary: Partial<Record<ModuleStatus, number>>;
}

// ------------------------------------------------------------------ claims and results
export interface Evidence {
  id: string;
  kind: string;
  description: string;
  supports: boolean;
  statistic: JsonRecord;
  source_run_id: string | null;
}

export interface Uncertainty {
  quantity: string;
  kind: string;
  method: string;
  interpretation: string;
  value: number | null;
  lower: number | null;
  upper: number | null;
  level: number | null;
  details: JsonRecord;
}

export interface StatusHistoryEntry {
  status: string;
  at: string;
  reason: string;
  evidence_run_id?: string | null;
  [key: string]: unknown;
}

export interface Claim {
  id: string;
  statement: string;
  claim_type: string;
  epistemic_status: EpistemicStatus;
  variables: string[];
  expression: string | null;
  latex: string | null;
  assumptions: string[];
  supporting_evidence: Evidence[];
  contradictory_evidence: Evidence[];
  limitations: string[];
  alternatives: string[];
  falsification_criteria: string[];
  validity_domain: JsonRecord;
  uncertainty: Uncertainty[];
  data: JsonRecord;
  status_history?: StatusHistoryEntry[];
  entity_type?: string;
  _version?: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
  properties: JsonRecord;
}

export interface DocumentVersion {
  version: number;
  changed_at: string;
  note: string;
  body: JsonRecord;
}

export interface ClaimDetail extends Claim {
  evidence_chain: {
    claim: Claim;
    supporting: GraphEdge[];
    contradicting: GraphEdge[];
    history: DocumentVersion[];
    other: GraphEdge[];
  };
  history: DocumentVersion[];
}

export type Visualization = JsonRecord & { type?: string; title?: string };

export interface DiscoveryResult {
  run_id: string;
  module_id: string;
  algorithm: string;
  algorithm_version: string;
  status: RunStatus;
  summary: string;
  claims: Claim[];
  metrics: JsonRecord;
  uncertainty: Uncertainty[];
  artifacts: { id: string; name: string; media_type: string; path: string | null; description: string }[];
  visualizations: Visualization[];
  provenance: JsonRecord;
  warnings: string[];
  safeguards: JsonRecord[];
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
}

export interface DiscoveryRequest {
  dataset_id: string;
  research_project_id?: string;
  algorithm?: string | null;
  target_variables: string[];
  feature_variables: string[];
  time_variable?: string | null;
  configuration: JsonRecord;
  constraints: JsonRecord;
  random_seed: number;
}

export interface RunSummary {
  id: string;
  module_id: string;
  algorithm: string;
  status: RunStatus;
  progress: number;
  dataset_id: string;
  project_id: string;
  message: string;
  created_at: string;
}

export interface Run extends RunSummary {
  request: DiscoveryRequest;
  result: DiscoveryResult | null;
  updated_at: string;
}

export interface Hypothesis {
  id: string;
  project_id: string;
  statement: string;
  associated_observations: string[];
  predicted_outcomes: string[];
  proposed_mechanism: string | null;
  assumptions: string[];
  supporting_evidence: unknown[];
  contradictory_evidence: unknown[];
  falsification_criteria: string[];
  suggested_experiments: string[];
  uncertainty: string | null;
  test: JsonRecord | null;
  source: string;
  status: EpistemicStatus;
  status_history: StatusHistoryEntry[];
  history?: DocumentVersion[];
  [key: string]: unknown;
}

// ------------------------------------------------------------------ knowledge graph
export interface KgNode {
  id: string;
  type: string;
  label: string;
  status: string | null;
  [key: string]: unknown;
}

export interface KnowledgeGraph {
  nodes: KgNode[];
  edges: GraphEdge[];
}

// ------------------------------------------------------------------ workflows
export interface WorkflowNode {
  id: string;
  type: string;
  module: string | null;
  algorithm: string | null;
  configuration: JsonRecord;
  target_variables: string[];
  feature_variables: string[];
  time_variable: string | null;
  depends_on: string[];
  condition: JsonRecord | null;
  optional: boolean;
}

export interface WorkflowSpec {
  id: string;
  name: string;
  description: string;
  project_id: string;
  nodes: WorkflowNode[];
  budget: JsonRecord;
  [key: string]: unknown;
}

export interface WorkflowTemplates {
  templates: Record<string, WorkflowSpec>;
  node_types: string[];
}

export interface WorkflowNodeState {
  status: string;
  run_id?: string;
  module?: string;
  summary?: string;
  error?: string | null;
  reason?: string;
  report_id?: string;
  approved_by?: string;
  warnings?: string[];
  [key: string]: unknown;
}

export interface WorkflowRun {
  id: string;
  workflow_id: string;
  workflow_name?: string;
  dataset_id: string;
  status: string;
  nodes: Record<string, WorkflowNodeState>;
  approvals?: Record<string, { by: string; at: string }>;
  started_at?: string;
  finished_at?: string;
  run_ids?: string[];
  [key: string]: unknown;
}

// ------------------------------------------------------------------ simulation
export interface SimParameter {
  default: number;
  min?: number;
  max?: number;
  unit?: string;
  description?: string;
  integer?: boolean;
}

export interface SimModel {
  id: string;
  name: string;
  family: string;
  formulation: string;
  interpretation: string;
  parameters: Record<string, SimParameter>;
  state_variables: string[];
  assumptions: string[];
  initial_conditions: { defaults?: Record<string, number>; description?: string } | JsonRecord;
  boundary_conditions: string;
  solver: string;
  observables: string[];
  expected_behaviours: string[];
  valid_ranges: Record<string, [number, number]>;
  numerical_limitations: string[];
  supported_discovery_modules: string[];
  references: string[];
  default_t_max: number;
  output_format: string;
  options: Record<string, string>;
}

export interface SimResult {
  model: string;
  columns: string[];
  n_rows: number;
  dataset_id?: string;
  data: { columns: string[]; index: number[]; data: unknown[][] };
}

// ------------------------------------------------------------------ benchmarks, reports
export interface Benchmark {
  id: string;
  category: string;
  description: string;
  module: string;
  algorithm: string;
  noise_levels: number[];
  negative: boolean;
  slow: boolean;
}

export interface BenchmarkCell {
  benchmark: string;
  module: string;
  seed: number;
  noise: number;
  negative: boolean;
  outcome: string;
  score: JsonRecord;
  status: string;
  runtime_s: number;
  [key: string]: unknown;
}

export interface BenchmarkReport {
  id: string;
  created_at: string;
  source_version: string | null;
  quick: boolean;
  seeds: number[];
  summary: {
    cells: number;
    passed: number;
    failed: number;
    errors: number;
    skipped: number;
    recovery_rate: number | null;
    negative_control_pass_rate: number | null;
  };
  cells: BenchmarkCell[];
  markdown: string;
}

export interface Report {
  id: string;
  title: string;
  run_ids: string[];
  hypothesis_ids: string[];
  path?: string;
  created_at: string;
  markdown: string;
}

export interface ExportResult {
  id: string;
  download: string;
}
