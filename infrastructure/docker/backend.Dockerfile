# Container image for Amir's FastAPI order-processing backend (the service Cloud Run scales).
# Build from the repository root:
#   docker build -f infrastructure/docker/backend.Dockerfile -t intelligent-autoscaling-api:local .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install runtime dependencies only. backend/requirements.txt also lists the
# test tools (pytest, httpx2); they are filtered out so the production image is
# smaller and has less attack surface. Copied before the code so this layer is
# cached when only application code changes.
COPY backend/requirements.txt /tmp/requirements.txt
RUN grep -vE '^(pytest|httpx2?)([=<>~ !].*)?$' /tmp/requirements.txt > /tmp/runtime.txt \
 && pip install -r /tmp/runtime.txt \
 && rm /tmp/requirements.txt /tmp/runtime.txt

COPY backend/app ./app

# Never run as root inside the container.
# Amir's metrics_storage.py writes its CSV to <project root>/ml/data/raw, which
# inside this image resolves to /ml/data/raw, so that folder must be writable.
# On Cloud Run the container filesystem is in-memory and lost on shutdown, so
# that CSV is for local runs only.
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /ml/data/raw && chown -R appuser /ml
USER appuser

# Cloud Run sends traffic to the port in $PORT (8080 by default).
ENV PORT=8080
EXPOSE 8080

# One uvicorn process per container: Cloud Run scales by adding containers,
# so the per-instance capacity we measure is the capacity of exactly this setup.
# Shell form + exec so $PORT is expanded and uvicorn receives SIGTERM directly.
CMD exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT}" --no-access-log
