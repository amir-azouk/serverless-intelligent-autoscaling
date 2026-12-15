# Docker image for the autoscaling controller.
# Build from the repo root:
#   docker build -f infrastructure/docker/controller.Dockerfile -t autoscaling-controller:local .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

COPY controller/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

COPY controller ./controller
# Needed by the mock prediction API and the test feeder.
COPY workload/scenarios.py ./workload/scenarios.py
COPY infrastructure/scripts/feed_scenario_metrics.py ./infrastructure/scripts/feed_scenario_metrics.py

RUN useradd --create-home --uid 10001 appuser
USER appuser

ENV PORT=8080
EXPOSE 8080

# Run only one copy, because the controller keeps its state in memory.
CMD exec uvicorn controller.service:app --host 0.0.0.0 --port "${PORT}"
