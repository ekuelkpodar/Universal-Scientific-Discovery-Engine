# USDE web app

Browser interface for the Universal Scientific Discovery Engine. It is a thin client of the USDE REST
API (`/api/v1`, served by `usde serve`); all computation happens in the Python backend.

Stack: Next.js (App Router), React, TypeScript (strict), Tailwind CSS. Charts (line/scatter, bar,
heatmap, histogram, node-link network with a deterministic force layout) are small hand-written SVG
components in `src/components/charts/`; there is no chart library.

## The no-fake-data rule

Every number, chart, count, claim and status shown by this app comes from an API response. The app
never hard-codes example results, statistics, charts or "insights", and never fills gaps with
invented values. When something does not exist yet, the page says so and explains how to create it
(for example "Load a demo dataset"). Claims are always shown as candidates with their epistemic
status, assumptions, limitations, evidence and validity domain. Module and integration statuses
(operational / experimental / partial / planned / unavailable) are shown as the backend reports them,
and planned or unavailable modules cannot be started from the UI. Please keep it that way when
changing the app.

## Run locally

Requirements: Node.js 20.9+ (22 recommended) and a running USDE API.

```bash
# 1. API (from the repository root)
usde serve --port 8000            # CORS allows http://localhost:3000 by default (USDE_CORS_ORIGINS)

# 2. Web app
cd apps/web
npm install
npm run dev                        # http://localhost:3000
```

Production build:

```bash
npm run build
node .next/standalone/server.js    # or: npm start
```

(`next.config.ts` sets `output: "standalone"`. When running `server.js` outside Docker, copy
`.next/static` to `.next/standalone/.next/static` first; `npm start` works without that step.)

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `NEXT_PUBLIC_USDE_API_URL` | `http://localhost:8000` | API base URL used by the browser. Inlined at build time. |

The API URL and an optional bearer token can also be set at runtime on the **Settings** page; both
are stored in the browser's `localStorage`. A token is needed only when the server sets
`USDE_API_TOKENS`; it is sent as `Authorization: Bearer <token>` (also for SSE progress streams and
file downloads, which are fetched rather than linked for that reason).

## Docker

```bash
docker build -t usde-web --build-arg NEXT_PUBLIC_USDE_API_URL=http://localhost:8000 apps/web
docker run -p 3000:3000 usde-web
```

The API URL must be reachable from the user's browser, not only from inside the Docker network.

## Scripts

| Command | What it does |
|---|---|
| `npm run dev` | development server on port 3000 |
| `npm run build` | production build |
| `npm start` | serve the production build on port 3000 |
| `npm run lint` | ESLint (`eslint-config-next`, core-web-vitals + TypeScript) |
| `npm run typecheck` | `tsc --noEmit` |
| `npm test` | `node --test` unit tests of the API error and SSE parsing (`src/lib/errors.test.ts`) |

## Layout

```
src/app/            pages (App Router): dashboard, datasets, discovery, modules, runs, claims,
                    hypotheses, knowledge-graph, workflows, workflow-runs, simulation, benchmarks,
                    integrations, reports, settings
src/components/     UI building blocks, claim cards, run result view, parameter form, charts
src/lib/api.ts      typed fetch client (errors, pagination helper, SSE reader, downloads)
src/lib/errors.ts   ApiError and parsing of {"error": {code, message, request_id, details}}
src/lib/types.ts    response types, derived from real API responses
src/lib/status.ts   labels, colours and explanations of epistemic, module and run statuses
```

Run progress in the Discovery Lab and on run pages is followed with server-sent events
(`GET /runs/{id}/events`) and falls back to polling `GET /runs/{id}` if the stream cannot be opened.
