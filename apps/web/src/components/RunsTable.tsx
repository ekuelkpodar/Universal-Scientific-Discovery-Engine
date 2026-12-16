import Link from "next/link";
import type { RunSummary } from "@/lib/types";
import { fmtDateShort } from "@/lib/format";
import { RunStatusBadge } from "./ui";

export function RunsTable({ runs, caption }: { runs: RunSummary[]; caption: string }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
            <th scope="col" className="py-2 pr-3 font-medium">Run</th>
            <th scope="col" className="py-2 pr-3 font-medium">Module / algorithm</th>
            <th scope="col" className="py-2 pr-3 font-medium">Status</th>
            <th scope="col" className="py-2 pr-3 font-medium">Message</th>
            <th scope="col" className="py-2 font-medium">Created</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} className="border-b border-slate-100 align-top hover:bg-slate-50">
              <td className="py-2 pr-3">
                <Link href={`/runs/${r.id}`} className="font-mono text-xs text-teal-800 underline">
                  {r.id}
                </Link>
              </td>
              <td className="py-2 pr-3">
                <span className="text-slate-900">{r.module_id}</span>
                {r.algorithm ? <span className="block font-mono text-xs text-slate-600">{r.algorithm}</span> : null}
              </td>
              <td className="py-2 pr-3">
                <RunStatusBadge status={r.status} />
              </td>
              <td className="max-w-xs py-2 pr-3 text-slate-700">
                <span className="line-clamp-2">{r.message || "—"}</span>
              </td>
              <td className="whitespace-nowrap py-2 text-slate-600">{fmtDateShort(r.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
