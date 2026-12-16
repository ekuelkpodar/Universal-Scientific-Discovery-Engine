# syntax=docker/dockerfile:1
# Multi-stage build of the USDE web app (Next.js standalone output).
#
#   docker build -t usde-web --build-arg NEXT_PUBLIC_USDE_API_URL=http://localhost:8000 apps/web
#   docker run -p 3000:3000 usde-web
#
# NEXT_PUBLIC_USDE_API_URL is inlined at build time and is used by the *browser*, so it must be a URL
# the user's browser can reach (not a docker-internal hostname). It can also be overridden at runtime
# on the Settings page.

FROM node:22-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

FROM node:22-alpine AS build
WORKDIR /app
ARG NEXT_PUBLIC_USDE_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_USDE_API_URL=$NEXT_PUBLIC_USDE_API_URL \
    NEXT_TELEMETRY_DISABLED=1
COPY --from=deps /app/node_modules ./node_modules
COPY . .
RUN npm run build

FROM node:22-alpine AS runtime
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0
RUN addgroup -S usde && adduser -S usde -G usde
COPY --from=build --chown=usde:usde /app/.next/standalone ./
COPY --from=build --chown=usde:usde /app/.next/static ./.next/static
USER usde
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD wget -qO- http://127.0.0.1:3000/ >/dev/null || exit 1
CMD ["node", "server.js"]
