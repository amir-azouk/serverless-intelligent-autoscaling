import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from controller.contracts import (
    ApplyResult,
    ApplyStatus,
    MetricsSnapshot,
    MetricsSource,
    PredictionInput,
    ScalingDecision,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "controller" / "examples"


def load(name):
    return json.loads((EXAMPLES / name).read_text())


def test_member2_original_format_still_validates():
    p = PredictionInput.model_validate(load("prediction.json"))
    assert p.consensus_prediction == 85.5
    assert p.unit == "requests_per_second"
    assert p.expert_spread == pytest.approx(6.0)


def test_prediction_typo_is_rejected():
    data = load("prediction.json")
    data["consensus_predicton"] = data.pop("consensus_prediction")
    with pytest.raises(ValidationError):
        PredictionInput.model_validate(data)


def test_negative_prediction_is_rejected():
    data = load("prediction.json") | {"lstm_prediction": -1}
    with pytest.raises(ValidationError):
        PredictionInput.model_validate(data)


def test_metrics_source_is_required():
    data = load("metrics_simulated.json")
    del data["source"]
    with pytest.raises(ValidationError):
        MetricsSnapshot.model_validate(data)


def test_simulated_metrics_validate():
    m = MetricsSnapshot.model_validate(load("metrics_simulated.json"))
    assert m.source is MetricsSource.SIMULATED_WORKLOAD
    assert m.cpu_utilisation is None  # simulator cannot see container CPU


def test_metrics_interval_must_be_positive():
    data = load("metrics_simulated.json") | {"interval_seconds": 0}
    with pytest.raises(ValidationError):
        MetricsSnapshot.model_validate(data)


def test_metrics_use_team_dataset_field_names():
    team_fields = {"timestamp", "request_count", "request_rate", "avg_latency_ms",
                   "p95_latency_ms", "error_rate", "cpu_utilisation",
                   "memory_utilisation", "active_instances"}
    assert team_fields <= set(MetricsSnapshot.model_fields)


def test_decision_example_validates():
    d = ScalingDecision.model_validate(load("decision_dry_run.json"))
    assert d.apply.status is ApplyStatus.NOT_ATTEMPTED


def test_success_requires_api_confirmation():
    with pytest.raises(ValidationError):
        ApplyResult(status=ApplyStatus.SUCCEEDED)
    ok = ApplyResult(status=ApplyStatus.SUCCEEDED, confirmed_at=datetime.now(timezone.utc),
                     operation_name="projects/p/locations/europe-west2/operations/123")
    assert ok.confirmed_at is not None


def test_failed_apply_requires_error():
    with pytest.raises(ValidationError):
        ApplyResult(status=ApplyStatus.FAILED)


def test_min_target_must_match_target_config():
    data = load("decision_dry_run.json") | {"minimum_instances_target": 5}
    with pytest.raises(ValidationError):
        ScalingDecision.model_validate(data)


def test_predictive_decision_needs_prediction():
    data = load("decision_dry_run.json") | {"predicted_request_rate": None}
    with pytest.raises(ValidationError):
        ScalingDecision.model_validate(data)


def test_cannot_apply_when_nothing_changes():
    data = load("decision_dry_run.json")
    data["target_config"] = data["current_config"]
    data["minimum_instances_target"] = data["current_config"]["min_instances"]
    data["scaling_recommendation"] = "hold"
    data["apply"] = {"status": "pending", "operation_name": "op"}
    with pytest.raises(ValidationError):
        ScalingDecision.model_validate(data)


def test_min_cannot_exceed_max():
    data = load("decision_dry_run.json")
    data["target_config"] = {"min_instances": 11, "max_instances": 10, "max_concurrency": 80}
    data["minimum_instances_target"] = 11
    with pytest.raises(ValidationError):
        ScalingDecision.model_validate(data)
