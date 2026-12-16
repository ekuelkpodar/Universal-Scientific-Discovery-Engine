"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { api } from "@/lib/api";
import { useApi, useApiUrl } from "@/lib/useApi";

const NAV: { href: string; label: string; match?: string[] }[] = [
  { href: "/", label: "Dashboard" },
  { href: "/datasets", label: "Datasets" },
  { href: "/discovery", label: "Discovery Lab" },
  { href: "/modules", label: "Modules" },
  { href: "/runs", label: "Runs" },
  { href: "/claims", label: "Claims & Hypotheses", match: ["/claims", "/hypotheses"] },
  { href: "/knowledge-graph", label: "Knowledge Graph" },
  { href: "/workflows", label: "Workflows", match: ["/workflows", "/workflow-runs"] },
  { href: "/simulation", label: "Simulation Lab" },
  { href: "/benchmarks", label: "Benchmarks" },
  { href: "/integrations", label: "Integrations" },
  { href: "/reports", label: "Reports & Exports" },
  { href: "/settings", label: "Settings" },
];

function ConnectionStatus() {
  const health = useApi(() => api.health(), []);
  const url = useApiUrl();
  let dot = "bg-slate-400";
  let text = "Checking API…";
  if (health.data) {
    dot = "bg-emerald-500";
    text = `API ${health.data.status}, v${health.data.version}`;
  } else if (health.error) {
    dot = "bg-red-500";
    text = "API unreachable";
  }
  return (
    <div className="border-t border-slate-700 px-4 py-3 text-xs text-slate-300" aria-live="polite">
      <p className="flex items-center gap-2">
        <span aria-hidden="true" className={`inline-block h-2 w-2 rounded-full ${dot}`} />
        {text}
      </p>
      <p className="mt-0.5 truncate font-mono text-[11px] text-slate-400" title={url}>
        {url}
      </p>
    </div>
  );
}

export function Sidebar() {
  const pathname = usePathname() ?? "/";
  const isActive = (item: (typeof NAV)[number]) =>
    item.href === "/" ? pathname === "/" : (item.match ?? [item.href]).some((m) => pathname === m || pathname.startsWith(`${m}/`));
  return (
    <div className="w-full shrink-0 bg-slate-900 md:w-60">
    <aside className="flex w-full flex-col text-slate-100 md:sticky md:top-0 md:h-screen">
      <div className="px-4 py-4">
        <Link href="/" className="block rounded">
          <span className="block text-base font-semibold tracking-tight text-white">USDE</span>
          <span className="block text-xs text-slate-300">Universal Scientific Discovery Engine</span>
        </Link>
      </div>
      <nav aria-label="Main" className="flex-1 overflow-y-auto px-2 pb-2">
        <ul className="flex flex-wrap gap-1 md:block md:space-y-0.5">
          {NAV.map((item) => {
            const active = isActive(item);
            return (
              <li key={item.href}>
                <Link
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  className={`block rounded-md px-3 py-1.5 text-sm ${active ? "bg-teal-700 font-medium text-white" : "text-slate-200 hover:bg-slate-800 hover:text-white"}`}
                >
                  {item.label}
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
      <ConnectionStatus />
    </aside>
    </div>
  );
}
