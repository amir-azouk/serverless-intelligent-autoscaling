from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException

from controller.contracts import PredictionRequest
from ml.consensus import combine_predictions
from ml.contracts import PredictionResponse
from ml.models import CNN1DForecaster, LSTMForecaster, MLPForecaster
from ml.preprocessing import WindowConfig


logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    "mlp": MLPForecaster,
    "lstm": LSTMForecaster,
    "cnn": CNN1DForecaster,
}


class Predictor:
    def __init__(self, model_dir: Path):
        report = json.loads(
            (model_dir / "report.json").read_text(encoding="utf-8")
        )

        if (
            report.get("schema_version") != "1.0"
            or report.get("source") != "simulated_workload"
            or report.get("unit") != "requests_per_second"
            or report.get("prediction_horizon_seconds") != 60
            or report.get("window_config") != asdict(WindowConfig())
        ):
            raise ValueError(
                "Checkpoint report does not match the API contract"
            )

        self.weights = report["expert_weights"]

        # Check that the saved consensus weights are valid.
        combine_predictions(
            {name: 0.0 for name in MODEL_CLASSES},
            self.weights,
        )

        self.models = {}

        for name, model_class in MODEL_CLASSES.items():
            model = model_class()

            state = torch.load(
                model_dir / f"{name}.pt",
                map_location="cpu",
                weights_only=True,
            )

            model.load_state_dict(state)
            self.models[name] = model.eval()

        self.version = f"consensus-{model_dir.name}"[:100]

    def predict(self, rates, service=None):
        inputs = torch.tensor(
            rates,
            dtype=torch.float32,
        ).reshape(1, 12, 1)

        with torch.inference_mode():
            predictions = {
                name: float(model(inputs).item())
                for name, model in self.models.items()
            }

        consensus = combine_predictions(
            predictions,
            self.weights,
        )

        return PredictionResponse(
            timestamp=datetime.now(timezone.utc),
            mlp_prediction=predictions["mlp"],
            lstm_prediction=predictions["lstm"],
            cnn_prediction=predictions["cnn"],
            consensus_prediction=consensus,
            service=service,
            model_version=self.version,
            expert_weights=self.weights,
        )


def create_app(model_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        path = Path(
            model_dir
            or os.getenv(
                "MODEL_DIR",
                "ml/artifacts/run-001",
            )
        )

        app.state.predictor = None

        try:
            app.state.predictor = Predictor(path)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ):
            logger.exception(
                "Could not load prediction checkpoints from %s",
                path,
            )

        yield

    app = FastAPI(
        title="Workload Prediction API",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():
        if app.state.predictor is None:
            raise HTTPException(
                status_code=503,
                detail="Models are not loaded",
            )

        return {"status": "ready"}

    @app.post(
        "/api/v1/predictions",
        response_model=PredictionResponse,
    )
    def predictions(request: PredictionRequest):
        observations = request.observations

        if (
            request.schema_version != "1.0"
            or len(observations) != 12
        ):
            raise HTTPException(
                status_code=422,
                detail="Expected schema 1.0 and 12 observations",
            )

        if any(
            row.source != "simulated_workload"
            or abs(row.interval_seconds - 5.0) > 0.5
            or row.request_rate is None
            or not math.isfinite(row.request_rate)
            for row in observations
        ):
            raise HTTPException(
                status_code=422,
                detail="Expected valid 5-second simulated rates",
            )

        if len({
            row.experiment_id for row in observations
        }) > 1:
            raise HTTPException(
                status_code=422,
                detail="Observations must share an experiment",
            )

        if any(
            (
                current.timestamp - previous.timestamp
            ).total_seconds() > 7.5
            for previous, current in zip(
                observations,
                observations[1:],
            )
        ):
            raise HTTPException(
                status_code=422,
                detail="Observation window contains a gap",
            )

        if app.state.predictor is None:
            raise HTTPException(
                status_code=503,
                detail="Models are not loaded",
            )

        try:
            return app.state.predictor.predict(
                [row.request_rate for row in observations],
                request.service,
            )
        except (ValueError, RuntimeError):
            logger.exception("Prediction failed")

            raise HTTPException(
                status_code=503,
                detail="Prediction failed",
            )

    return app


app = create_app()