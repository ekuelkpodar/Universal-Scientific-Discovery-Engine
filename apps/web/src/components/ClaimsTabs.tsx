import Link from "next/link";

export function ClaimsTabs({ active }: { active: "claims" | "hypotheses" }) {
  const cls = (on: boolean) => `rounded-t-md border-b-2 px-4 py-2 text-sm font-medium ${on ? "border-teal-700 text-teal-900" : "border-transparent text-slate-600 hover:text-slate-900"}`;
  return (
    <nav aria-label="Claims and hypotheses" className="mb-4 flex gap-2 border-b border-slate-200">
      <Link href="/claims" className={cls(active === "claims")} aria-current={active === "claims" ? "page" : undefined}>
        Claims
      </Link>
      <Link href="/hypotheses" className={cls(active === "hypotheses")} aria-current={active === "hypotheses" ? "page" : undefined}>
        Hypotheses
      </Link>
    </nav>
  );
}
