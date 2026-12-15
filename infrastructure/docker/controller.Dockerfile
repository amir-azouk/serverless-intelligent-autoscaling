# Container image for the Member 3 autoscaling controller.
# Build from the repository root:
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
# Only needed by the local mock prediction server and metrics feeder.
COPY workload/scenarios.py ./workload/scenarios.py
COPY infrastructure/scripts/feed_scenario_metrics.py ./infrastructure/scripts/feed_scenario_metrics.py

RUN useradd --create-home --uid 10001 appuser
USER appuser

ENV PORT=8080
EXPOSE 8080

# Exactly one process: the controller keeps its cooldown state in memory, so it
# must never run as two copies at once (see step 6: max-instances=1 on Cloud Run).
CMD exec uvicorn controller.service:app --host 0.0.0.0 --port "${PORT}"
