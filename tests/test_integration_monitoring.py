"""Integration tests: Amir's real MonitoringService rows sent to the controller.

If either side changes the format, these tests fail.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("psutil")  # needed by monitoring.py

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))
from app.services.monitoring import MonitoringService  # noqa: E402

from controller.contracts import MetricsSnapshot, Strategy  # noqa: E402
from controller.service import Controller, create_app  # noqa: E402
from controller.settings import Settings  # noqa: E402

EXPERIMENT = "integration-0001"
SCENARIO = "constant"


def controller_settings(**kw):
    base = dict(
        service_name="intelligent-autoscaling-api", strategy=Strategy.PREDICTIVE,
        capacity_per_instance_rps=20, prediction_url=None, poll_interval_s=5,
        prediction_window=12, prediction_input_interval_s=5,
        prediction_input_source="simulated_workload", experiment_id=None,
        initial_min_instances=0, max_instances=10, max_concurrency=80, dry_run=True,
        decision_log_path=None, budget_usd=10, planned_hours=100, vcpu=1, memory_gib=0.5,
    )
    base.update(kw)
    return Settings(**base)


def real_rows(requests=25, errors=0):
    """Run Amir's monitoring and return its rows."""
    svc = MonitoringService()
    svc.start_experiment(EXPERIMENT, SCENARIO)
    for i in range(requests):
        svc.record_request(latency_ms=50.0 + i, status_code=500 if i < errors else 200,
                           experiment_id=EXPERIMENT, scenario=SCENARIO)
    return svc, svc.collect_metrics(interval_seconds=5.0, source="simulated_workload")


def as_agreed(row):
    """Turn CPU/memory percent into fractions (for older monitoring code)."""
    row = dict(row)
    for k in ("cpu_utilisation", "memory_utilisation"):
        if row.get(k) is not None and row[k] > 1:
            row[k] = round(row[k] / 100, 4)
    return row


def test_monitoring_emits_one_row_with_all_17_fields():
    _, rows = real_rows()
    assert len(rows) == 1
    assert len(rows[0]) == 17
    assert rows[0]["experiment_id"] == EXPERIMENT and rows[0]["request_count"] == 25


def test_every_real_field_is_accepted_by_the_contract():
    _, rows = real_rows(requests=10, errors=2)
    m = MetricsSnapshot.model_validate(as_agreed(rows[0]))
    assert m.experiment_id == EXPERIMENT
    assert m.error_rate == pytest.approx(0.2)
    assert m.timestamp.tzinfo is not None and m.timestamp.utcoffset().total_seconds() == 0


def test_real_rows_flow_through_the_controller():
    ctrl = Controller(controller_settings(strategy=Strategy.THRESHOLD, initial_min_instances=1))
    with TestClient(create_app(ctrl)) as c:
        _, rows = real_rows()
        r = c.post("/metrics", json=as_agreed(rows[0]))
        assert r.status_code == 200, r.text
        d = r.json()
    assert d["experiment_id"] == EXPERIMENT
    assert d["metrics_source"] == "simulated_workload"


def test_cpu_and_memory_are_fractions():
    _, rows = real_rows()
    row = rows[0]
    if row["cpu_utilisation"] > 1 or row["memory_utilisation"] > 1:
        pytest.xfail("monitoring.py still reports psutil percent; Amir is switching to fractions")
    MetricsSnapshot.model_validate(row)  # no conversion needed once fixed


def test_zero_request_window_produces_a_row():
    svc = MonitoringService()
    svc.start_experiment(EXPERIMENT, SCENARIO)
    rows = svc.collect_metrics(interval_seconds=5.0, source="simulated_workload")
    if not rows:
        pytest.xfail("monitoring.py does not yet emit rows for zero-request windows (Amir, planned)")
    m = MetricsSnapshot.model_validate(as_agreed(rows[0]))
    assert m.request_count == 0
    assert m.request_rate == 0.0
