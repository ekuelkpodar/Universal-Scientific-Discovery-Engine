import { api, streamRunEvents, type ProgressEvent } from "./api";
import { TERMINAL_RUN } from "./status";

export type FollowMode = "sse" | "polling";

/**
 * Follow a run until it reaches a terminal status: server-sent events first, polling `GET /runs/{id}`
 * as the fallback. Resolves with the final status.
 */
export async function followRun(runId: string, onProgress: (e: ProgressEvent, mode: FollowMode) => void, signal: AbortSignal): Promise<string> {
  try {
    return await streamRunEvents(runId, (e) => onProgress(e, "sse"), signal);
  } catch (err) {
    if (signal.aborted) throw err;
  }
  for (;;) {
    if (signal.aborted) throw new DOMException("aborted", "AbortError");
    const r = await api.run(runId);
    onProgress({ status: r.status, progress: r.progress, message: r.message }, "polling");
    if (TERMINAL_RUN.has(r.status)) return r.status;
    await new Promise((res) => setTimeout(res, 1000));
  }
}
