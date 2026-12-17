"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { api } from "@/lib/api";
import { useApi, useApiUrl } from "@/lib/useApi";
import { Icon } from "./icons";

type NavItem = { href: string; label: string; icon: keyof typeof Icon; match?: string[] };

const GROUPS: { title: string; items: NavItem[] }[] = [
  { title: "Start", items: [{ href: "/", label: "Home", icon: "home" }] },
  {
    title: "Discover",
    items: [
      { href: "/discovery", label: "Discovery Lab", icon: "flask" },
      { href: "/datasets", label: "Datasets", icon: "database" },
      { href: "/modules", label: "Methods", icon: "grid" },
    ],
  },
  {
    title: "Results",
    items: [
      { href: "/runs", label: "Runs", icon: "list" },
      { href: "/claims", label: "Claims & Hypotheses", icon: "badge", match: ["/claims", "/hypotheses"] },
      { href: "/knowledge-graph", label: "Knowledge Graph", icon: "graph" },
      { href: "/reports", label: "Reports & Exports", icon: "doc" },
    ],
  },
  {
    title: "Advanced",
    items: [
      { href: "/workflows", label: "Workflows", icon: "flow", match: ["/workflows", "/workflow-runs"] },
      { href: "/simulation", label: "Simulation Lab", icon: "wave" },
      { href: "/benchmarks", label: "Benchmarks", icon: "gauge" },
    ],
  },
  {
    title: "System",
    items: [
      { href: "/integrations", label: "Integrations", icon: "plug" },
      { href: "/settings", label: "Settings", icon: "gear" },
    ],
  },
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
    <div className="border-t border-slate-800 px-4 py-3 text-xs text-slate-300" aria-live="polite">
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
  const isActive = (item: NavItem) =>
    item.href === "/" ? pathname === "/" : (item.match ?? [item.href]).some((m) => pathname === m || pathname.startsWith(`${m}/`));
  return (
    <div className="w-full shrink-0 bg-slate-950 md:w-64">
      <aside className="flex w-full flex-col text-slate-100 md:sticky md:top-0 md:h-screen">
        <div className="px-4 py-5">
          <Link href="/" className="flex items-center gap-3 rounded">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-teal-500 to-cyan-700 text-white shadow">
              <Icon.logo className="h-5 w-5" />
            </span>
            <span>
              <span className="block text-base font-semibold tracking-tight text-white">USDE</span>
              <span className="block text-[11px] leading-tight text-slate-400">Universal Scientific Discovery Engine</span>
            </span>
          </Link>
        </div>
        <nav aria-label="Main" className="flex-1 overflow-y-auto px-3 pb-3">
          {GROUPS.map((g) => (
            <div key={g.title} className="mb-3">
              <p className="px-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">{g.title}</p>
              <ul className="flex flex-wrap gap-1 md:block md:space-y-0.5">
                {g.items.map((item) => {
                  const active = isActive(item);
                  const I = Icon[item.icon];
                  return (
                    <li key={item.href}>
                      <Link
                        href={item.href}
                        aria-current={active ? "page" : undefined}
                        className={`flex items-center gap-2.5 rounded-md px-3 py-1.5 text-sm ${active ? "bg-teal-600/20 font-medium text-white ring-1 ring-inset ring-teal-500/40" : "text-slate-300 hover:bg-slate-800 hover:text-white"}`}
                      >
                        <I className={`h-4 w-4 ${active ? "text-teal-300" : "text-slate-400"}`} />
                        {item.label}
                      </Link>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>
        <ConnectionStatus />
      </aside>
    </div>
  );
}
