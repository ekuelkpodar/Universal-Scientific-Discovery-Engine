/** Presentation metadata (labels, colours, explanations) for statuses defined by the backend. */
import type { EpistemicStatus, ModuleStatus } from "./types";
import { EPISTEMIC_STATUSES } from "./types";

export interface StatusStyle {
  label: string;
  /** Tailwind classes for a badge (background, text, border). Text colours meet WCAG AA on their background. */
  badge: string;
  /** Solid colour used for swatches and graph nodes. */
  color: string;
  explanation: string;
}

export const EPISTEMIC: Record<EpistemicStatus, StatusStyle> = {
  proposed: {
    label: "Proposed",
    badge: "bg-slate-100 text-slate-800 border-slate-300",
    color: "#64748b",
    explanation: "Put forward for testing; no evidence assessed yet.",
  },
  observed: {
    label: "Observed",
    badge: "bg-sky-50 text-sky-900 border-sky-300",
    color: "#0284c7",
    explanation: "Describes a regularity seen in the data; no test against a null model.",
  },
  statistically_supported: {
    label: "Statistically supported",
    badge: "bg-blue-50 text-blue-900 border-blue-300",
    color: "#2563eb",
    explanation: "Survived a stated statistical test (e.g. permutation or FDR control). Not causal.",
  },
  model_supported: {
    label: "Model supported",
    badge: "bg-indigo-50 text-indigo-900 border-indigo-300",
    color: "#4f46e5",
    explanation: "A fitted model reproduces held-out data under stated assumptions. A candidate, not a law.",
  },
  mechanistically_plausible: {
    label: "Mechanistically plausible",
    badge: "bg-violet-50 text-violet-900 border-violet-300",
    color: "#7c3aed",
    explanation: "Consistent with a known mechanism or domain principle; not directly tested.",
  },
  causally_supported_under_assumptions: {
    label: "Causally supported (under assumptions)",
    badge: "bg-fuchsia-50 text-fuchsia-900 border-fuchsia-300",
    color: "#a21caf",
    explanation: "Causal identification holds only if the listed assumptions (e.g. no hidden confounders) hold.",
  },
  independently_validated: {
    label: "Independently validated",
    badge: "bg-emerald-50 text-emerald-900 border-emerald-400",
    color: "#059669",
    explanation: "Confirmed on independent data or by an independent method (needs an evidence run).",
  },
  reproduced: {
    label: "Reproduced",
    badge: "bg-teal-50 text-teal-900 border-teal-400",
    color: "#0d9488",
    explanation: "Re-obtained in a separate run or study (needs an evidence run).",
  },
  contradicted: {
    label: "Contradicted",
    badge: "bg-orange-50 text-orange-900 border-orange-300",
    color: "#ea580c",
    explanation: "Some evidence conflicts with the claim; it is not refuted outright.",
  },
  falsified: {
    label: "Falsified",
    badge: "bg-red-50 text-red-900 border-red-300",
    color: "#dc2626",
    explanation: "A falsification criterion was met (needs an evidence run).",
  },
  unresolved: {
    label: "Unresolved",
    badge: "bg-amber-50 text-amber-900 border-amber-300",
    color: "#d97706",
    explanation: "Evidence is insufficient or mixed; no conclusion is drawn.",
  },
  superseded: {
    label: "Superseded",
    badge: "bg-stone-100 text-stone-700 border-stone-300",
    color: "#78716c",
    explanation: "Replaced by a newer claim or analysis.",
  },
};

/** Statuses for which the API requires an `evidence_run_id`. */
export const NEEDS_EVIDENCE_RUN: EpistemicStatus[] = ["independently_validated", "reproduced", "falsified"];

export function epistemicStyle(status: string | null | undefined): StatusStyle {
  if (status && (EPISTEMIC_STATUSES as readonly string[]).includes(status)) return EPISTEMIC[status as EpistemicStatus];
  return { label: status || "unknown", badge: "bg-white text-slate-700 border-slate-300", color: "#94a3b8", explanation: "Status not recognised by this interface." };
}

export const MODULE_STATUS: Record<ModuleStatus, StatusStyle & { runnable: boolean }> = {
  operational: {
    label: "Operational",
    badge: "bg-emerald-50 text-emerald-900 border-emerald-400",
    color: "#059669",
    explanation: "Real algorithm, tested, benchmarked where applicable.",
    runnable: true,
  },
  experimental: {
    label: "Experimental",
    badge: "bg-amber-50 text-amber-900 border-amber-400",
    color: "#d97706",
    explanation: "Real algorithm with limited testing or known weaknesses. Interpret results with extra care.",
    runnable: true,
  },
  partial: {
    label: "Partial",
    badge: "bg-sky-50 text-sky-900 border-sky-400",
    color: "#0284c7",
    explanation: "Some advertised methods exist, others do not. Only listed algorithms can run.",
    runnable: true,
  },
  planned: {
    label: "Planned",
    badge: "bg-slate-100 text-slate-700 border-slate-300 border-dashed",
    color: "#94a3b8",
    explanation: "Designed, but no executable algorithm yet. Cannot be run.",
    runnable: false,
  },
  unavailable: {
    label: "Unavailable",
    badge: "bg-red-50 text-red-900 border-red-300",
    color: "#dc2626",
    explanation: "Needs an optional dependency or service that is missing. Cannot be run.",
    runnable: false,
  },
};

export const MODULE_STATUS_ORDER: ModuleStatus[] = ["operational", "experimental", "partial", "planned", "unavailable"];

export function moduleStatusStyle(status: string) {
  return MODULE_STATUS[status as ModuleStatus] ?? { ...MODULE_STATUS.unavailable, label: status };
}

export const RUN_STATUS: Record<string, { label: string; badge: string; explanation: string }> = {
  queued: { label: "Queued", badge: "bg-slate-100 text-slate-800 border-slate-300", explanation: "Waiting for a worker." },
  running: { label: "Running", badge: "bg-blue-50 text-blue-900 border-blue-300", explanation: "In progress." },
  succeeded: { label: "Succeeded", badge: "bg-emerald-50 text-emerald-900 border-emerald-400", explanation: "Ran to completion; see claims for what was found." },
  inconclusive: {
    label: "Inconclusive",
    badge: "bg-amber-50 text-amber-900 border-amber-300",
    explanation: "Ran correctly, but the evidence was insufficient for any claim.",
  },
  failed: { label: "Failed", badge: "bg-red-50 text-red-900 border-red-300", explanation: "The run raised an error." },
  cancelled: { label: "Cancelled", badge: "bg-stone-100 text-stone-700 border-stone-300", explanation: "Cancelled on request." },
  completed: { label: "Completed", badge: "bg-emerald-50 text-emerald-900 border-emerald-400", explanation: "All nodes finished or were skipped." },
  awaiting_approval: {
    label: "Awaiting approval",
    badge: "bg-amber-50 text-amber-900 border-amber-400",
    explanation: "A human must approve before the workflow continues.",
  },
  skipped: { label: "Skipped", badge: "bg-white text-slate-600 border-slate-300", explanation: "Not executed." },
  pass: { label: "Pass", badge: "bg-emerald-50 text-emerald-900 border-emerald-400", explanation: "" },
  fail: { label: "Fail", badge: "bg-red-50 text-red-900 border-red-300", explanation: "" },
  error: { label: "Error", badge: "bg-red-50 text-red-900 border-red-300", explanation: "" },
};

export const TERMINAL_RUN = new Set(["succeeded", "failed", "inconclusive", "cancelled"]);
