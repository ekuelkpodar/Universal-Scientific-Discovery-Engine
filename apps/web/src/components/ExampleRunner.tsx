"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { api } from "@/lib/api";
import type { GuidedExample } from "@/lib/examples";
import { ErrorBox, btn } from "./ui";
import { Icon } from "./icons";

type Phase = "idle" | "loading-data" | "running" | "error";

export function ExampleCard({ example }: { example: GuidedExample }) {
  const router = useRouter();
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<unknown>(null);

  async function run() {
    setError(null);
    try {
      setPhase("loading-data");
      const ds = await api.loadDemo(example.demo);
      setPhase("running");
      const run = await api.runModule(
        example.module,
        {
          dataset_id: ds.id,
          target_variables: example.request.target_variables ?? [],
          feature_variables: example.request.feature_variables ?? [],
          time_variable: example.request.time_variable ?? null,
          configuration: {},
          constraints: {},
          random_seed: 0,
        },
        { wait: true },
      );
      router.push(`/runs/${run.id}`);
    } catch (e) {
      setError(e);
      setPhase("error");
    }
  }

  const busy = phase === "loading-data" || phase === "running";
  return (
    <article className="flex flex-col rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-teal-500 hover:shadow">
      <p className="text-xs font-medium uppercase tracking-wide text-teal-800">{example.field}</p>
      <h3 className="mt-1 text-base font-semibold text-slate-900">{example.question}</h3>
      <p className="mt-2 flex-1 text-sm text-slate-600">{example.explains}</p>
      <dl className="mt-3 space-y-1 text-xs text-slate-600">
        <div className="flex gap-1">
          <dt className="font-medium text-slate-700">Data:</dt>
          <dd className="font-mono">{example.demo}</dd>
        </div>
        <div className="flex gap-1">
          <dt className="font-medium text-slate-700">Method:</dt>
          <dd>{example.method}</dd>
        </div>
      </dl>
      <button type="button" className={`${btn.primary} mt-4 w-full`} onClick={run} disabled={busy} aria-live="polite">
        {busy ? (
          <>
            <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/40 border-t-white" aria-hidden="true" />
            {phase === "loading-data" ? "Loading data…" : "Running discovery…"}
          </>
        ) : (
          <>
            <Icon.play className="h-4 w-4" /> Run this example
          </>
        )}
      </button>
      {phase === "error" ? (
        <div className="mt-3">
          <ErrorBox error={error} title="The example could not run" />
        </div>
      ) : null}
    </article>
  );
}
