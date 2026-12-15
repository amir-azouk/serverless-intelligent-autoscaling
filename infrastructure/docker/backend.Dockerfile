# Docker image for Amir's backend (the service Cloud Run scales).
# Build from the repo root:
#   docker build -f infrastructure/docker/backend.Dockerfile -t intelligent-autoscaling-api:local .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies, but skip the test tools (pytest, httpx).
COPY backend/requirements.txt /tmp/requirements.txt
RUN grep -vE '^(pytest|httpx2?)([=<>~ !].*)?$' /tmp/requirements.txt > /tmp/runtime.txt \
 && pip install -r /tmp/runtime.txt \
 && rm /tmp/requirements.txt /tmp/runtime.txt

COPY backend/app ./app

# Run as a normal user, not root.
# Amir's code saves its CSV to /ml/data/raw, so that folder must be writable.
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /ml/data/raw && chown -R appuser /ml
USER appuser

# Cloud Run uses port 8080.
ENV PORT=8080
EXPOSE 8080

# Start the app (one process per container).
CMD exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT}" --no-access-log
