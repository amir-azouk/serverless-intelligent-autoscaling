
import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.routes.orders import router as orders_router
from app.services.monitoring import monitoring_service
from app.services.metrics_storage import save_metrics


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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


@app.get("/")
def root():
    return {
        "message": "Intelligent Serverless Autoscaling Application"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


app.include_router(orders_router)
