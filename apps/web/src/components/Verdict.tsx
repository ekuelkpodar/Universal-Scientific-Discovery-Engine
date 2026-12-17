import type { DiscoveryResult } from "@/lib/types";
import { epistemicStyle } from "@/lib/status";
import { EpistemicBadge } from "./ui";
import { Icon } from "./icons";

/**
 * Plain-language reading of a run: what was found, how strongly it is supported, and what it does not mean.
 * Everything shown is taken from the run result; nothing is inferred beyond the claim's own fields.
 */
export function Verdict({ result }: { result: DiscoveryResult }) {
  const claims = result.claims ?? [];
  const main = claims[0];

  if (result.status === "failed" || result.status === "cancelled") {
    return (
      <Panel tone="red" icon={<Icon.alert className="h-5 w-5" />} heading={result.status === "failed" ? "The run did not complete" : "The run was cancelled"}>
        <p>{result.error || "No error message was recorded."}</p>
      </Panel>
    );
  }
  if (!main) {
    return (
      <Panel tone="amber" icon={<Icon.minusCircle className="h-5 w-5" />} heading="Nothing convincing was found">
        <p>
          No candidate passed the checks this method requires. That is a valid outcome: the engine reports it instead of presenting a weak pattern as a
          discovery. Try another method, more data, or different variables.
        </p>
      </Panel>
    );
  }

  const style = epistemicStyle(main.epistemic_status);
  const support = main.supporting_evidence?.length ?? 0;
  const against = main.contradictory_evidence?.length ?? 0;
  return (
    <section aria-labelledby="verdict-h" className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
      <div className="h-1.5" style={{ background: style.color }} aria-hidden="true" />
      <div className="p-5">
        <div className="flex flex-wrap items-center gap-2">
          <h2 id="verdict-h" className="text-xs font-semibold uppercase tracking-wide text-slate-600">
            What the engine found
          </h2>
          <EpistemicBadge status={main.epistemic_status} />
          {claims.length > 1 ? <span className="text-xs text-slate-600">+ {claims.length - 1} more claim{claims.length > 2 ? "s" : ""} below</span> : null}
        </div>
        <p className="mt-3 break-words text-xl font-semibold text-slate-900">{main.statement}</p>
        {main.expression && main.expression !== main.statement ? (
          <p className="mt-1 break-words font-mono text-xs text-slate-500" title="Full-precision expression">
            {main.expression}
          </p>
        ) : null}

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <Fact label="How strong is it?" value={style.label}>
            {style.explanation}
          </Fact>
          <Fact label="Checks passed" value={String(support)} good>
            Independent tests the claim survived (for example held-out prediction or a null model).
          </Fact>
          <Fact label="Checks against" value={String(against)} bad={against > 0}>
            {against ? "Evidence that conflicts with the claim; read it before relying on the result." : "No recorded evidence contradicts the claim."}
          </Fact>
        </div>

        <p className="mt-4 flex gap-2 rounded-lg bg-slate-50 p-3 text-sm text-slate-700">
          <Icon.alert className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
          <span>
            <strong className="font-semibold">What this does not mean:</strong> a fitted formula is a candidate description of this dataset, valid within the
            range of the data and the listed assumptions. It is not a proven law or a causal claim.
            {main.limitations?.length ? ` The claim lists ${main.limitations.length} limitation${main.limitations.length > 1 ? "s" : ""} below.` : ""}
          </span>
        </p>
      </div>
    </section>
  );
}

function Fact({ label, value, children, good, bad }: { label: string; value: string; children: React.ReactNode; good?: boolean; bad?: boolean }) {
  const color = bad ? "text-orange-800" : good ? "text-emerald-800" : "text-slate-900";
  return (
    <div className="rounded-lg border border-slate-200 p-3">
      <p className="text-xs font-medium text-slate-600">{label}</p>
      <p className={`mt-0.5 text-base font-semibold ${color}`}>{value}</p>
      <p className="mt-1 text-xs text-slate-600">{children}</p>
    </div>
  );
}

function Panel({ tone, icon, heading, children }: { tone: "red" | "amber"; icon: React.ReactNode; heading: string; children: React.ReactNode }) {
  const cls = tone === "red" ? "border-red-300 bg-red-50 text-red-950" : "border-amber-300 bg-amber-50 text-amber-950";
  return (
    <section className={`rounded-xl border p-5 ${cls}`} role={tone === "red" ? "alert" : undefined}>
      <h2 className="flex items-center gap-2 text-base font-semibold">
        {icon}
        {heading}
      </h2>
      <div className="mt-2 text-sm">{children}</div>
    </section>
  );
}
