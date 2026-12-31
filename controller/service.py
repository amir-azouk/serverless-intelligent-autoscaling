"""The controller's web service (port 8001).

- POST /metrics: receives Amir's metrics rows.
- POST /predictions: receives a forecast (mainly for tests).
- Every 5 s it sends the last 12 rows to Endri's API (PREDICTION_URL) and acts on the forecast.
- GET /decisions/latest and GET /decisions: for the dashboard.
- GET /health and GET /stats: status checks.

Each experiment (EXPERIMENT_ID from the generator) starts from a clean state:
instance count, cooldown, anti-flapping history, forecast and window are reset,
so scenarios can be compared fairly. Cooldown and anti-flapping still work as
normal inside an experiment. The decision history is kept for the dashboard.

Run: uvicorn controller.service:app --port 8001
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
    """Keeps the controller's state in memory."""

    def __init__(self, settings: Settings, clock: Callable[[], datetime] = utcnow):
        if not settings.dry_run:
            # Making real Cloud Run changes isn't built yet.
            raise RuntimeError("Live mode is not implemented yet: keep DRY_RUN=true until step 6")
        self.settings = settings
        self.cfg = settings.controller_config()
        self.clock = clock
        self.state = GuardState()
        self.current = settings.initial_service_config()
        self.latest_prediction: Optional[PredictionInput] = None
        self.latest_metrics: Optional[MetricsSnapshot] = None
        self.decisions: deque[ScalingDecision] = deque(maxlen=1000)
        # The last 12 rows sent to Endri's API.
        self.window: deque[MetricsSnapshot] = deque(maxlen=settings.prediction_window)
        self.rows_received = 0
        self.rows_ignored = 0  # rows skipped (no rate, or a different experiment)
        self.experiment_id: Optional[str] = None  # experiment we are working on now
        self.experiments_started = 0
        self._lock = threading.Lock()
        self._log_path = Path(settings.decision_log_path) if settings.decision_log_path else None

    # Inputs

    def on_prediction(self, prediction: PredictionInput,
                      for_experiment: Optional[str] = None) -> Optional[ScalingDecision]:
        with self._lock:
            # Drop a forecast that was asked for before a new experiment started.
            if for_experiment is not None and for_experiment != self.experiment_id:
                return None
            self.latest_prediction = prediction
            if self.settings.strategy is Strategy.PREDICTIVE:
                return self._decide()
            return None

    def _usable(self, metrics: MetricsSnapshot) -> bool:
        """Use a row only if it has a rate and is from the right experiment."""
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
            if metrics.experiment_id != self.experiment_id:
                self._start_experiment(metrics.experiment_id)
            self.latest_metrics = metrics
            if (metrics.source.value == self.settings.prediction_input_source
                    and abs(metrics.interval_seconds - self.settings.prediction_input_interval_s) <= 0.5
                    and (not self.window or metrics.timestamp > self.window[-1].timestamp)):
                self.window.append(metrics)
            if self.settings.strategy is Strategy.THRESHOLD:
                return self._decide()
            return None

    def _start_experiment(self, experiment_id: Optional[str]) -> None:
        """Reset everything that would carry one experiment into the next."""
        if self.experiment_id is not None or self.experiments_started:
            log.info("new experiment %s: resetting controller state", experiment_id)
        self.experiment_id = experiment_id
        self.experiments_started += 1
        self.state = GuardState()
        self.current = self.settings.initial_service_config()
        self.latest_prediction = None
        self.latest_metrics = None
        self.window.clear()

    def prediction_request(self) -> Optional[PredictionRequest]:
        """The last 12 rows, or None if we don't have 12 yet or the newest row is too old."""
        with self._lock:
            if len(self.window) < self.settings.prediction_window:
                return None
            # Stop predicting when metrics stop arriving (e.g. the generator has finished).
            age = (self.clock() - self.window[-1].timestamp).total_seconds()
            if age > max(15, 3 * self.settings.prediction_input_interval_s):
                return None
            return PredictionRequest(service=self.settings.service_name, observations=list(self.window))

    # Decisions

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
        # Dry run: pretend the change happened.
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
                "experiment_id": self.experiment_id,
                "experiments_started": self.experiments_started,
                "config_changes": self.state.changes_applied,
                "direction_reversals": self.state.direction_reversals,
                "current_config": self.current.model_dump(),
            }


def request_prediction(url: str, body: PredictionRequest, timeout_s: float = 3.0) -> PredictionInput:
    req = urllib.request.Request(
        url, data=body.model_dump_json().encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        return PredictionInput.model_validate_json(resp.read())


async def poll_predictions(controller: Controller, url: str, interval_s: float) -> None:
    while True:
        try:
            body = controller.prediction_request()
            if body is None:
                log.info("waiting for %d recent observations before asking for a prediction",
                         controller.settings.prediction_window)
            else:
                experiment = body.observations[-1].experiment_id
                p = await asyncio.to_thread(request_prediction, url, body)
                controller.on_prediction(p, for_experiment=experiment)
        except Exception as exc:  # log the error and keep going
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
