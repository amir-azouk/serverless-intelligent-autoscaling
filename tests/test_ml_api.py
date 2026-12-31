from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json

import pytest
import torch
from fastapi.testclient import TestClient

from controller.contracts import PredictionInput
from ml.api import MODEL_CLASSES, create_app
from ml.preprocessing import WindowConfig


@pytest.fixture
def model_dir(tmp_path):
    # Untrained weights are only for testing that the API is wired correctly.
    path = tmp_path / "test-run"
    path.mkdir()

    for name, model_class in MODEL_CLASSES.items():
        torch.save(
            model_class().state_dict(),
            path / f"{name}.pt",
        )

    report = {
        "schema_version": "1.0",
        "source": "simulated_workload",
        "unit": "requests_per_second",
        "prediction_horizon_seconds": 60,
        "window_config": asdict(WindowConfig()),
        "expert_weights": {
            "mlp": 0.2,
            "lstm": 0.5,
            "cnn": 0.3,
        },
    }

    (path / "report.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    return path


def payload():
    start = datetime(
        2026,
        1,
        1,
        tzinfo=timezone.utc,
    )

    return {
        "schema_version": "1.0",
        "service": "intelligent-autoscaling-api",
        "observations": [
            {
                "timestamp": (
                    start + timedelta(seconds=5 * i)
                ).isoformat(),
                "interval_seconds": 5,
                "source": "simulated_workload",
                "experiment_id": "test-experiment",
                "request_rate": float(i + 1),
            }
            for i in range(12)
        ],
    }


def test_prediction_matches_controller_contract(model_dir):
    with TestClient(create_app(model_dir)) as client:
        assert client.get("/health").status_code == 200

        response = client.post(
            "/api/v1/predictions",
            json=payload(),
        )

    assert response.status_code == 200

    result = PredictionInput.model_validate(
        response.json()
    )

    assert result.prediction_horizon_seconds == 60
    assert result.consensus_prediction >= 0
    assert sum(
        result.expert_weights.values()
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "problem",
    ["short", "null", "source", "gap", "experiment"],
)
def test_invalid_window_is_rejected(model_dir, problem):
    body = payload()
    observations = body["observations"]

    if problem == "short":
        observations.pop()

    elif problem == "null":
        observations[0]["request_rate"] = None

    elif problem == "source":
        for row in observations:
            row["source"] = "cloud_monitoring"

    elif problem == "gap":
        observations[-1]["timestamp"] = (
            "2026-01-01T00:02:00+00:00"
        )

    else:
        observations[-1]["experiment_id"] = "other"

    with TestClient(create_app(model_dir)) as client:
        response = client.post(
            "/api/v1/predictions",
            json=body,
        )

    assert response.status_code == 422


def test_missing_models_return_unavailable(tmp_path):
    app = create_app(tmp_path / "missing")

    with TestClient(app) as client:
        assert client.get("/health").status_code == 503

        response = client.post(
            "/api/v1/predictions",
            json=payload(),
        )

    assert response.status_code == 503