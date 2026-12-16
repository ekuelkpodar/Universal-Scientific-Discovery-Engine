# USDE API image (core profile). Heavy optional backends are separate build args, never installed by default.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    USDE_DATA_DIR=/var/lib/usde USDE_BLAS_THREADS=1
WORKDIR /app

ARG USDE_EXTRAS=api,io
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install ".[${USDE_EXTRAS}]" \
 && useradd --create-home --uid 10001 usde \
 && mkdir -p /var/lib/usde && chown usde /var/lib/usde
ENV USDE_DOMAIN_DIR=/app/configs/domains
USER usde
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health').status==200 else 1)"
CMD ["usde", "serve", "--host", "0.0.0.0", "--port", "8000"]
