import { EPISTEMIC, MODULE_STATUS, MODULE_STATUS_ORDER } from "@/lib/status";
import { EPISTEMIC_STATUSES } from "@/lib/types";
import { EpistemicBadge, ModuleStatusBadge } from "./ui";

export function EpistemicLegend({ compact = false }: { compact?: boolean }) {
  return (
    <details className="rounded-md border border-slate-200 bg-white text-sm" open={!compact}>
      <summary className="cursor-pointer px-3 py-2 font-medium text-slate-800 hover:bg-slate-50">
        Epistemic status legend
        <span className="ml-2 font-normal text-slate-600">every claim is a candidate with a stated evidence level, never a fact</span>
      </summary>
      <ul className="grid gap-x-6 gap-y-2 border-t border-slate-100 p-3 sm:grid-cols-2 xl:grid-cols-3">
        {EPISTEMIC_STATUSES.map((s) => (
          <li key={s} className="flex flex-col gap-0.5">
            <span>
              <EpistemicBadge status={s} />
            </span>
            <span className="text-xs text-slate-600">{EPISTEMIC[s].explanation}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

export function ModuleStatusLegend() {
  return (
    <div className="rounded-md border border-slate-200 bg-white p-3 text-sm">
      <p className="mb-2 font-medium text-slate-800">Module status legend</p>
      <ul className="grid gap-x-6 gap-y-2 sm:grid-cols-2 xl:grid-cols-5">
        {MODULE_STATUS_ORDER.map((s) => (
          <li key={s} className="flex flex-col gap-0.5">
            <span>
              <ModuleStatusBadge status={s} />
            </span>
            <span className="text-xs text-slate-600">{MODULE_STATUS[s].explanation}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
