import { test } from "node:test";
import assert from "node:assert/strict";
import { ApiError, parseApiError, parseSseBlock } from "./errors.ts";

test("parses the USDE error envelope", () => {
  const e = parseApiError(404, '{"error":{"code":"not_found","message":"unknown run \'x\'","request_id":"req_1"}}', "req_hdr");
  assert.ok(e instanceof ApiError);
  assert.equal(e.status, 404);
  assert.equal(e.code, "not_found");
  assert.equal(e.message, "unknown run 'x'");
  assert.equal(e.requestId, "req_1");
});

test("keeps validation details and formats them", () => {
  const body = JSON.stringify({
    error: {
      code: "invalid_input",
      message: "request validation failed",
      request_id: "req_2",
      details: [{ loc: ["body", "reason"], msg: "String should have at least 3 characters" }],
    },
  });
  const e = parseApiError(422, body);
  assert.deepEqual(e.detailLines(), ["body.reason: String should have at least 3 characters"]);
});

test("falls back to the header request id and FastAPI detail", () => {
  const e = parseApiError(401, '{"detail":"missing or invalid bearer token"}', "req_3");
  assert.equal(e.message, "missing or invalid bearer token");
  assert.equal(e.requestId, "req_3");
});

test("handles non-JSON bodies", () => {
  const e = parseApiError(502, "<html>Bad gateway</html>");
  assert.equal(e.code, "http_error");
  assert.match(e.message, /^HTTP 502/);
  assert.equal(e.requestId, null);
});

test("parses SSE blocks", () => {
  const ev = parseSseBlock('event: progress\ndata: {"status": "running", "progress": 0.5, "message": "x"}');
  assert.deepEqual(ev, { event: "progress", data: { status: "running", progress: 0.5, message: "x" } });
  assert.equal(parseSseBlock(": comment"), null);
});
