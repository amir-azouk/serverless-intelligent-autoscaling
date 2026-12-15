"""Fake prediction API for testing until Endri's models are ready.

Same endpoint as Endri's: POST /api/v1/predictions. It is not a real model.
- naive (default): predicts the average of the recent traffic.
- oracle: reads the future from Amir's scenario (a "perfect" prediction).

Results are labelled "mock-naive" or "mock-oracle" so they're never mistaken for real ML.

Run: MOCK_MODE=oracle SCENARIO=spike uvicorn controller.mock_predictions:app --port 8002
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

from fastapi import FastAPI

from controller.contracts import PredictionInput, PredictionRequest
from workload.scenarios import get_request_rate

HORIZON_S = 60
# Make the three fake models slightly different from each other.
EXPERT_BIAS = {"mlp": -0.08, "lstm": 0.06, "cnn": 0.02}
WEIGHTS = {"mlp": 0.3, "lstm": 0.4, "cnn": 0.3}


def oracle_forecast(scenario: str, elapsed_s: float, duration_s: int,
                    base_rate: int, peak_rate: int) -> float:
    """Average real traffic over the next 60 s."""
    total = 0.0
    for k in range(HORIZON_S):
        t = (elapsed_s + k) % duration_s
        total += get_request_rate(scenario, t, duration_s, base_rate, peak_rate)
    return total / HORIZON_S


def build_prediction(now: datetime, forecast: float, mode: str = "oracle") -> PredictionInput:
    experts = {name: max(0.0, forecast * (1 + bias)) for name, bias in EXPERT_BIAS.items()}
    consensus = sum(WEIGHTS[n] * v for n, v in experts.items())
    return PredictionInput(
        timestamp=now,
        prediction_horizon_seconds=HORIZON_S,
        service=os.environ.get("SERVICE_NAME", "intelligent-autoscaling-api"),
        model_version=f"mock-{mode}",
        mlp_prediction=round(experts["mlp"], 2),
        lstm_prediction=round(experts["lstm"], 2),
        cnn_prediction=round(experts["cnn"], 2),
        consensus_prediction=round(consensus, 2),
        expert_weights=WEIGHTS,
    )


app = FastAPI(title="MOCK prediction API (not ML)")
_START = time.monotonic()


@app.post("/api/v1/predictions", response_model=PredictionInput)
def predict(body: PredictionRequest) -> PredictionInput:
    mode = os.environ.get("MOCK_MODE", "naive")
    if mode == "oracle":
        forecast = oracle_forecast(
            scenario=os.environ.get("SCENARIO", "spike"),
            elapsed_s=time.monotonic() - _START,
            duration_s=int(os.environ.get("DURATION", "300")),
            base_rate=int(os.environ.get("BASE_RATE", "5")),
            peak_rate=int(os.environ.get("PEAK_RATE", "60")),
        )
    else:
        mode = "naive"
        forecast = sum(o.request_rate for o in body.observations) / len(body.observations)
    return build_prediction(datetime.now(timezone.utc), forecast, mode)
