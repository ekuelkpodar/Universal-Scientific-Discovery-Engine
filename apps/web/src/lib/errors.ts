/**
 * Error type and parsing for USDE API responses.
 *
 * Kept free of browser APIs and path aliases so it can be unit-tested with `node --test`.
 * The API returns `{"error": {"code", "message", "request_id", "details?"}}` on failure.
 */

export interface ApiErrorDetail {
  loc?: (string | number)[];
  msg?: string;
  [key: string]: unknown;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;
  readonly details: unknown;

  constructor(status: number, code: string, message: string, requestId: string | null = null, details: unknown = undefined) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }

  /** Validation details flattened to readable lines ("body.reason: String should have at least 3 characters"). */
  detailLines(): string[] {
    if (!Array.isArray(this.details)) return [];
    return (this.details as ApiErrorDetail[]).map((d) => {
      const loc = Array.isArray(d.loc) ? d.loc.join(".") : "";
      const msg = typeof d.msg === "string" ? d.msg : JSON.stringify(d);
      return loc ? `${loc}: ${msg}` : msg;
    });
  }
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/**
 * Build an ApiError from an HTTP status, the raw response text and the X-Request-ID header.
 * Handles the USDE error envelope, FastAPI's bare `{"detail": ...}` form, and non-JSON bodies.
 */
export function parseApiError(status: number, bodyText: string, headerRequestId: string | null = null): ApiError {
  let body: unknown = undefined;
  try {
    body = bodyText ? JSON.parse(bodyText) : undefined;
  } catch {
    body = undefined;
  }
  if (isRecord(body) && isRecord(body.error)) {
    const e = body.error;
    return new ApiError(
      status,
      typeof e.code === "string" ? e.code : "http_error",
      typeof e.message === "string" && e.message ? e.message : `HTTP ${status}`,
      typeof e.request_id === "string" ? e.request_id : headerRequestId,
      e.details,
    );
  }
  if (isRecord(body) && "detail" in body) {
    const d = body.detail;
    return new ApiError(status, "http_error", typeof d === "string" ? d : `HTTP ${status}`, headerRequestId, typeof d === "string" ? undefined : d);
  }
  const text = bodyText.trim().slice(0, 300);
  return new ApiError(status, "http_error", text ? `HTTP ${status}: ${text}` : `HTTP ${status}`, headerRequestId);
}

/** Error raised when the API cannot be reached at all (server down, CORS, DNS). */
export function networkError(baseUrl: string, cause: unknown): ApiError {
  const why = cause instanceof Error ? cause.message : String(cause);
  return new ApiError(0, "network_error", `Cannot reach the USDE API at ${baseUrl} (${why}). Is the server running? Check the URL in Settings.`);
}

/** Parse one server-sent-events block ("event: x\ndata: {...}") into its event name and JSON data. */
export function parseSseBlock(block: string): { event: string; data: unknown } | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const raw of block.split(/\r?\n/)) {
    if (!raw || raw.startsWith(":")) continue;
    const idx = raw.indexOf(":");
    const field = idx === -1 ? raw : raw.slice(0, idx);
    const value = idx === -1 ? "" : raw.slice(idx + 1).replace(/^ /, "");
    if (field === "event") event = value;
    else if (field === "data") dataLines.push(value);
  }
  if (dataLines.length === 0) return null;
  const text = dataLines.join("\n");
  try {
    return { event, data: JSON.parse(text) };
  } catch {
    return { event, data: text };
  }
}
