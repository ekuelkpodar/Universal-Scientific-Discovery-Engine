# Security model

## Hard rules (enforced in code and tested in `tests/security`)

- **No code execution from data.** Uploaded files are parsed as data only (CSV/TSV/JSON/Parquet/Excel/GraphML/GEXF).
  Pickle, NumPy, Torch, joblib, archives and executables are refused by extension **and** by magic bytes.
- **No untrusted deserialisation.** Models are never loaded from user-supplied weights or serialized objects.
- **Safe expressions.** Expressions are parsed through a Python-AST whitelist into SymPy. Attribute access, calls to
  non-whitelisted functions, lambdas, comprehensions and conditionals are rejected.
- **No commands from documents.** Literature records are stored and shown as data; nothing in them is executed or
  followed.
- **Egress is opt-in.** Literature connectors need `USDE_ALLOW_NETWORK=1`; external LLM use needs
  `USDE_ALLOW_EXTERNAL_LLM=1` and never receives raw private data. Outbound URLs pass an SSRF guard (http(s) only,
  no credentials in URLs, no private, loopback, link-local or metadata addresses, host allowlist for connectors).
- **Restricted data stays put.** Datasets marked `restricted` cannot be exported as raw data; any raw export needs a
  named authoriser and is written to the audit log.
- **Human approval for consequential actions.** Intervention and experiment-design outputs are advisory and marked
  `requires_human_approval`; workflow approval nodes block until a named person approves.

## API

Bearer tokens with roles (`USDE_API_TOKENS="token:role:name,..."`; viewer < researcher < admin);
`USDE_AUTH_REQUIRED=1` for shared deployments. Rate limiting per client, upload size and row/column limits,
security headers, structured errors without tracebacks, request ids, audit log (admin-only endpoint). Tokens are
compared in constant time.

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository rather than a public issue.
