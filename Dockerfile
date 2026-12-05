# syntax=docker/dockerfile:1.7
FROM python:3.11.9-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml requirements.lock ./
RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache -r requirements.lock

COPY README.md SUBMISSION.md ./
COPY configs ./configs
COPY src ./src
COPY tests ./tests

RUN uv pip install --python /app/.venv/bin/python --no-cache --no-deps -e . \
    && useradd --create-home --shell /bin/bash vigil \
    && mkdir -p /app/reports \
    && chown -R vigil:vigil /app

USER vigil

EXPOSE 8000

CMD ["vigilvoice", "eval-run", "--calls", "500", "--bench-turns", "5000", "--output-dir", "reports", "--run-tests"]
