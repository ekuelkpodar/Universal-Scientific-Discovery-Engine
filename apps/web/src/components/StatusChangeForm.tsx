"use client";

import { useState, type FormEvent } from "react";
import type { StatusChangeBody } from "@/lib/api";
import { EPISTEMIC, NEEDS_EVIDENCE_RUN } from "@/lib/status";
import { EPISTEMIC_STATUSES, type EpistemicStatus } from "@/lib/types";
import { btn, ErrorBox, hintCls, inputCls, labelCls } from "./ui";

export function StatusChangeForm({ current, onSubmit, withSupports = false, idPrefix }: { current: string; onSubmit: (b: StatusChangeBody) => Promise<void>; withSupports?: boolean; idPrefix: string }) {
  const [status, setStatus] = useState<EpistemicStatus>((EPISTEMIC_STATUSES as readonly string[]).includes(current) ? (current as EpistemicStatus) : "unresolved");
  const [reason, setReason] = useState("");
  const [evidenceRun, setEvidenceRun] = useState("");
  const [supports, setSupports] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [done, setDone] = useState(false);
  const needsRun = NEEDS_EVIDENCE_RUN.includes(status);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setDone(false);
    try {
      await onSubmit({
        status,
        reason: reason.trim(),
        evidence_run_id: evidenceRun.trim() || null,
        ...(withSupports && supports ? { supports: supports === "true" } : {}),
      });
      setReason("");
      setDone(true);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="space-y-3" aria-label="Change epistemic status">
      <div>
        <label htmlFor={`${idPrefix}-status`} className={labelCls}>New status</label>
        <select id={`${idPrefix}-status`} className={inputCls} value={status} onChange={(e) => setStatus(e.target.value as EpistemicStatus)}>
          {EPISTEMIC_STATUSES.map((s) => (
            <option key={s} value={s}>
              {EPISTEMIC[s].label}
            </option>
          ))}
        </select>
        <p className={hintCls}>{EPISTEMIC[status].explanation}</p>
      </div>
      <div>
        <label htmlFor={`${idPrefix}-reason`} className={labelCls}>
          Reason <span className="text-red-700">*</span>
        </label>
        <textarea id={`${idPrefix}-reason`} rows={3} className={inputCls} value={reason} onChange={(e) => setReason(e.target.value)} required minLength={3} placeholder="Why the status changes (recorded in the audit log)" />
      </div>
      <div>
        <label htmlFor={`${idPrefix}-run`} className={labelCls}>
          Evidence run ID {needsRun ? <span className="text-red-700">* required for this status</span> : <span className="font-normal text-slate-500">(optional)</span>}
        </label>
        <input id={`${idPrefix}-run`} className={`${inputCls} font-mono`} value={evidenceRun} onChange={(e) => setEvidenceRun(e.target.value)} required={needsRun} placeholder="run_…" />
        <p className={hintCls}>The run that provides the evidence (e.g. a validation on independent data).</p>
      </div>
      {withSupports ? (
        <div>
          <label htmlFor={`${idPrefix}-supports`} className={labelCls}>Evidence direction</label>
          <select id={`${idPrefix}-supports`} className={inputCls} value={supports} onChange={(e) => setSupports(e.target.value)}>
            <option value="">not specified</option>
            <option value="true">supports the hypothesis</option>
            <option value="false">contradicts the hypothesis</option>
          </select>
        </div>
      ) : null}
      <ErrorBox error={error} title="Status change rejected" />
      {done ? (
        <p role="status" className="text-sm text-emerald-900">
          Status updated.
        </p>
      ) : null}
      <button type="submit" className={btn.primary} disabled={busy || reason.trim().length < 3 || (needsRun && !evidenceRun.trim())}>
        {busy ? "Saving…" : "Change status"}
      </button>
    </form>
  );
}
