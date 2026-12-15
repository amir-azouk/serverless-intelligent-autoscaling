"""HTTP service around the decision engine.

Inputs
  * Metrics: pushed to POST /metrics (Amir's pipeline; the Cloud Monitoring
    reader from step 7). Rows with the agreed source and interval (5 s
    simulated_workload) also go into a rolling window of the last 12.
  * Predictions: every POLL_INTERVAL_S the controller POSTs that window to
    Endri's API (PREDICTION_URL, e.g. http://127.0.0.1:8003/api/v1/predictions)
    and acts on the PredictionInput it returns. Predictions can also be pushed
    to POST /predictions (tests, manual demos).

Outputs (agreed with Endri for the dashboard)
  * GET /decisions/latest  - the most recent ScalingDecision
  * GET /decisions         - recent history (newest last)
  * DECISION_LOG_PATH      - optional JSON-lines file with every decision, for experiments

Run locally:  uvicorn controller.service:app --port 8001
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException, Query

from controller.contracts import (
    MetricsSnapshot,
    PredictionInput,
    PredictionRequest,
    ScalingDecision,
    Strategy,
)
from controller.cooldown import GuardState
from controller.engine import decide
from controller.settings import Settings

log = logging.getLogger("controller")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Controller:
    """Holds the controller's in-memory state. One instance per process."""

    def __init__(self, settings: Settings, clock: Callable[[], datetime] = utcnow):
        if not settings.dry_run:
            # Applying changes to Cloud Run is added in step 6, with an executor
            # that only reports success after the Admin API confirms it.
            raise RuntimeError("Live mode is not implemented yet: keep DRY_RUN=true until step 6")
        self.settings = settings
        self.cfg = settings.controller_config()
        self.clock = clock
        self.state = GuardState()
        self.current = settings.initial_service_config()
        self.latest_prediction: Optional[PredictionInput] = None
        self.latest_metrics: Optional[MetricsSnapshot] = None
        self.decisions: deque[ScalingDecision] = deque(maxlen=1000)
        # Model input window: only rows matching the agreed source and interval.
        self.window: deque[MetricsSnapshot] = deque(maxlen=settings.prediction_window)
        self.rows_received = 0
        self.rows_ignored = 0  # null request_rate or another experiment
        self._lock = threading.Lock()
        self._log_path = Path(settings.decision_log_path) if settings.decision_log_path else None

    # -- inputs ---------------------------------------------------------------

    def on_prediction(self, prediction: PredictionInput) -> Optional[ScalingDecision]:
        with self._lock:
            self.latest_prediction = prediction
            if self.settings.strategy is Strategy.PREDICTIVE:
                return self._decide()
            return None

    def _usable(self, metrics: MetricsSnapshot) -> bool:
        """A row drives decisions only if it has a rate and belongs to the tracked experiment."""
        if metrics.request_rate is None:
            return False
        wanted = self.settings.experiment_id
        return wanted is None or metrics.experiment_id == wanted

    def on_metrics(self, metrics: MetricsSnapshot) -> Optional[ScalingDecision]:
        with self._lock:
            self.rows_received += 1
            if not self._usable(metrics):
                self.rows_ignored += 1
                return None
            self.latest_metrics = metrics
            if (metrics.source.value == self.settings.prediction_input_source
                    and abs(metrics.interval_seconds - self.settings.prediction_input_interval_s) <= 0.5
                    and (not self.window or metrics.timestamp > self.window[-1].timestamp)):
                self.window.append(metrics)
            if self.settings.strategy is Strategy.THRESHOLD:
                return self._decide()
            return None

    def prediction_request(self) -> Optional[PredictionRequest]:
        """The last 12 observations, or None while the window is still filling."""
        with self._lock:
            if len(self.window) < self.settings.prediction_window:
                return None
            return PredictionRequest(service=self.settings.service_name, observations=list(self.window))

    # -- decision -------------------------------------------------------------

    def _fresh_metrics(self, now: datetime) -> Optional[MetricsSnapshot]:
        m = self.latest_metrics
        if m is None:
            return None
        max_age = max(15, 2 * m.interval_seconds)
        return m if (now - m.timestamp).total_seconds() <= max_age else None

    def _decide(self) -> ScalingDecision:
        now = self.clock()
        strategy = self.settings.strategy
        d = decide(
            now,
            strategy,
            self.current,
            self.cfg,
            self.state,
            prediction=self.latest_prediction if strategy is Strategy.PREDICTIVE else None,
            metrics=self._fresh_metrics(now),
            experiment_id=self.latest_metrics.experiment_id if self.latest_metrics else None,
        )
        # Dry run: pretend the change happened so the next decision starts from it.
        self.current = d.target_config
        self.decisions.append(d)
        self._write_log(d)
        log.info("%s %s min=%s->%s blocked=%s", d.strategy.value, d.scaling_recommendation.value,
                 d.current_config.min_instances, d.minimum_instances_target,
                 [g.value for g in d.blocked_by])
        return d

    def _write_log(self, d: ScalingDecision) -> None:
        if self._log_path is None:
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a") as f:
            f.write(d.model_dump_json() + "\n")

    def stats(self) -> dict:
        with self._lock:
            return {
                "strategy": self.settings.strategy.value,
                "dry_run": self.settings.dry_run,
                "decisions": len(self.decisions),
                "prediction_window": f"{len(self.window)}/{self.settings.prediction_window}",
                "metrics_rows_received": self.rows_received,
                "metrics_rows_ignored": self.rows_ignored,
                "config_changes": self.state.changes_applied,
                "direction_reversals": self.state.direction_reversals,
                "current_config": self.current.model_dump(),
            }


def request_prediction(url: str, body: PredictionRequest, timeout_s: float = 3.0) -> PredictionInput:
    req = urllib.request.Request(
        url, data=body.model_dump_json().encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (URL from our own config)
        return PredictionInput.model_validate_json(resp.read())


async def poll_predictions(controller: Controller, url: str, interval_s: float) -> None:
    while True:
        try:
            body = controller.prediction_request()
            if body is None:
                log.info("waiting for %d observations before asking for a prediction",
                         controller.settings.prediction_window)
            else:
                p = await asyncio.to_thread(request_prediction, url, body)
                controller.on_prediction(p)
        except Exception as exc:  # keep going; a stale forecast is handled by the engine
            log.warning("prediction request failed: %s", exc)
        await asyncio.sleep(interval_s)


def create_app(controller: Optional[Controller] = None) -> FastAPI:
    holder: dict[str, Controller] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = Settings.from_env() if controller is None else controller.settings
        holder["c"] = controller or Controller(settings)
        task = None
        if settings.prediction_url:
            task = asyncio.create_task(
                poll_predictions(holder["c"], settings.prediction_url, settings.poll_interval_s))
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Autoscaling controller", version="0.4.0", lifespan=lifespan)

    def c() -> Controller:
        return holder["c"]

    @app.get("/health")
    def health():
        return {"status": "ok", "strategy": c().settings.strategy.value, "dry_run": c().settings.dry_run}

    @app.get("/stats")
    def stats():
        return c().stats()

    @app.post("/predictions", response_model=Optional[ScalingDecision])
    def post_prediction(prediction: PredictionInput):
        return c().on_prediction(prediction)

    @app.post("/metrics", response_model=Optional[ScalingDecision])
    def post_metrics(metrics: MetricsSnapshot):
        return c().on_metrics(metrics)

    @app.get("/decisions/latest", response_model=ScalingDecision)
    def latest_decision():
        if not c().decisions:
            raise HTTPException(status_code=404, detail="no decisions yet")
        return c().decisions[-1]

    @app.get("/decisions", response_model=list[ScalingDecision])
    def decisions(limit: int = Query(100, ge=1, le=1000)):
        return list(c().decisions)[-limit:]

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
