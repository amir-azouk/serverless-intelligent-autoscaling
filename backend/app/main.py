
import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from app.routes.orders import router as orders_router
from app.services.monitoring import monitoring_service
from app.services.metrics_storage import save_metrics
from app.services.controller_forwarder import forward_metrics


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Keeps background forwarding tasks alive until they finish.
_forwarding_tasks = set()


class ExperimentRequest(BaseModel):
    experiment_id: str
    scenario: str


async def collect_metrics_periodically():
    """Collect and store application metrics every five seconds."""

    last_collection_time = time.monotonic()

    while True:
        await asyncio.sleep(5)

        current_time = time.monotonic()
        actual_interval = current_time - last_collection_time
        last_collection_time = current_time

        try:
            metrics_records = monitoring_service.collect_metrics(
                interval_seconds=actual_interval,
                source="simulated_workload",
            )

            for metrics in metrics_records:
                save_metrics(metrics)
                logger.info("Workload metrics collected: %s", metrics)

            # Send the rows to the controller in the background (only if CONTROLLER_URL is set).
            if metrics_records:
                task = asyncio.create_task(asyncio.to_thread(forward_metrics, metrics_records))
                _forwarding_tasks.add(task)
                task.add_done_callback(_forwarding_tasks.discard)

        except Exception:
            logger.exception("Failed to collect workload metrics")


@asynccontextmanager
async def lifespan(app: FastAPI):
    metrics_task = asyncio.create_task(
        collect_metrics_periodically()
    )

    yield

    metrics_task.cancel()

    try:
        await metrics_task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="Intelligent Serverless Autoscaling",
    description="Simulated order-processing application for autoscaling experiments.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def collect_request_metrics(request: Request, call_next):
    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        # Only include simulated order requests in workload metrics.
        if request.method == "POST" and request.url.path == "/orders":
            latency_ms = (time.perf_counter() - start_time) * 1000

            experiment_id = request.headers.get("X-Experiment-ID")
            scenario = request.headers.get("X-Scenario")

            monitoring_service.record_request(
                latency_ms=latency_ms,
                status_code=status_code,
                experiment_id=experiment_id,
                scenario=scenario,
            )


@app.post("/experiments/start")
def start_experiment(experiment: ExperimentRequest):
    """Register the start of a workload experiment."""

    try:
        start_time = monitoring_service.start_experiment(
            experiment_id=experiment.experiment_id,
            scenario=experiment.scenario,
        )

        logger.info(
            "Experiment started: %s (%s)",
            experiment.experiment_id,
            experiment.scenario,
        )

        return {
            "message": "Experiment started successfully",
            "experiment_id": experiment.experiment_id,
            "scenario": experiment.scenario,
            "start_time": start_time.isoformat(),
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error


@app.post("/experiments/end")
def end_experiment(experiment: ExperimentRequest):
    """Register the completion of a workload experiment."""

    try:
        end_time = monitoring_service.end_experiment(
            experiment_id=experiment.experiment_id,
            scenario=experiment.scenario,
        )

        logger.info(
            "Experiment ended: %s (%s)",
            experiment.experiment_id,
            experiment.scenario,
        )

        return {
            "message": "Experiment ended successfully",
            "experiment_id": experiment.experiment_id,
            "scenario": experiment.scenario,
            "end_time": end_time.isoformat(),
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error


@app.get("/")
def root():
    return {
        "message": "Intelligent Serverless Autoscaling Application"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


app.include_router(orders_router)
