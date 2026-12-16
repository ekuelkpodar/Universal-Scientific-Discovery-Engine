import Link from "next/link";
import type { WorkflowNode, WorkflowNodeState } from "@/lib/types";
import { RunStatusBadge, Tag } from "./ui";

export function WorkflowNodesTable({ nodes, states, renderAction }: { nodes: WorkflowNode[]; states?: Record<string, WorkflowNodeState>; renderAction?: (nodeId: string, st: WorkflowNodeState | undefined) => React.ReactNode }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <caption className="sr-only">Workflow nodes</caption>
        <thead>
          <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
            <th scope="col" className="py-2 pr-3 font-medium">Node</th>
            <th scope="col" className="py-2 pr-3 font-medium">Type / module</th>
            <th scope="col" className="py-2 pr-3 font-medium">Depends on</th>
            <th scope="col" className="py-2 pr-3 font-medium">Condition</th>
            {states ? <th scope="col" className="py-2 pr-3 font-medium">Status</th> : null}
            {states ? <th scope="col" className="py-2 font-medium">Outcome</th> : null}
          </tr>
        </thead>
        <tbody>
          {nodes.map((n) => {
            const st = states?.[n.id];
            const approval = n.type === "human_approval";
            return (
              <tr key={n.id} className={`border-b border-slate-100 align-top ${approval ? "bg-violet-50" : ""}`}>
                <td className="py-2 pr-3 font-mono">
                  {n.id}
                  {n.optional ? <span className="ml-1 font-sans text-xs text-slate-500">(optional)</span> : null}
                </td>
                <td className="py-2 pr-3">
                  <Tag>{n.type}</Tag>
                  {n.module ? <span className="block text-xs text-slate-700">{n.module}</span> : null}
                  {approval ? <span className="mt-0.5 block text-xs font-medium text-violet-900">human approval gate</span> : null}
                </td>
                <td className="py-2 pr-3 font-mono text-xs text-slate-700">{n.depends_on.length ? n.depends_on.join(", ") : "—"}</td>
                <td className="py-2 pr-3 font-mono text-xs text-slate-700">{n.condition ? JSON.stringify(n.condition) : "—"}</td>
                {states ? <td className="py-2 pr-3">{st ? <RunStatusBadge status={st.status} /> : <span className="text-xs text-slate-500">not reached</span>}</td> : null}
                {states ? (
                  <td className="max-w-md py-2 text-slate-700">
                    {st?.summary ? <p>{st.summary}</p> : null}
                    {st?.reason ? <p className="text-xs text-slate-600">{st.reason}</p> : null}
                    {st?.error ? <p className="text-xs text-red-800">{st.error}</p> : null}
                    {st?.approved_by ? <p className="text-xs text-violet-900">approved by {st.approved_by}</p> : null}
                    {st?.run_id ? (
                      <Link href={`/runs/${st.run_id}`} className="font-mono text-xs text-teal-800 underline">
                        {st.run_id}
                      </Link>
                    ) : null}
                    {st?.report_id ? (
                      <Link href={`/reports?report=${st.report_id}`} className="font-mono text-xs text-teal-800 underline">
                        {st.report_id}
                      </Link>
                    ) : null}
                    {renderAction ? renderAction(n.id, st) : null}
                  </td>
                ) : null}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
