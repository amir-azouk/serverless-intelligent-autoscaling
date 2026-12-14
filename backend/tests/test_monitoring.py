
from datetime import datetime, timedelta, timezone

import pytest

from app.services.monitoring import MonitoringService


def test_start_experiment_records_start_time():
    service = MonitoringService()

    start_time = service.start_experiment(
        "experiment-001",
        "constant",
    )

    experiment = service.experiments[
        ("experiment-001", "constant")
    ]

    assert isinstance(start_time, datetime)
    assert start_time.tzinfo == timezone.utc
    assert experiment["start_time"] == start_time
    assert experiment["end_time"] is None


def test_cannot_start_same_experiment_twice():
    service = MonitoringService()

    service.start_experiment("experiment-001", "constant")

    with pytest.raises(ValueError, match="Experiment already exists"):
        service.start_experiment("experiment-001", "constant")


def test_end_experiment_records_end_time():
    service = MonitoringService()

    service.start_experiment("experiment-001", "constant")
    end_time = service.end_experiment("experiment-001", "constant")

    experiment = service.experiments[
        ("experiment-001", "constant")
    ]

    assert isinstance(end_time, datetime)
    assert end_time.tzinfo == timezone.utc
    assert experiment["end_time"] == end_time
    assert end_time >= experiment["start_time"]


def test_cannot_end_experiment_that_does_not_exist():
    service = MonitoringService()

    with pytest.raises(ValueError, match="Experiment not found"):
        service.end_experiment("experiment-001", "constant")


def test_cannot_end_experiment_twice():
    service = MonitoringService()

    service.start_experiment("experiment-001", "constant")
    service.end_experiment("experiment-001", "constant")

    with pytest.raises(ValueError, match="already ended"):
        service.end_experiment("experiment-001", "constant")


def test_completed_experiment_is_removed_after_metrics_collection():
    service = MonitoringService()

    service.start_experiment("experiment-001", "constant")
    service.record_request(
        latency_ms=50.0,
        status_code=200,
        experiment_id="experiment-001",
        scenario="constant",
    )
    service.end_experiment("experiment-001", "constant")

    records = service.collect_metrics(interval_seconds=5.0)

    assert len(records) == 1
    assert records[0]["experiment_id"] == "experiment-001"
    assert records[0]["scenario"] == "constant"
    assert records[0]["request_count"] == 1
    assert records[0]["avg_latency_ms"] == 50.0

    assert ("experiment-001", "constant") not in service.experiments

def test_request_rate_uses_experiment_overlap_duration(monkeypatch):
    service = MonitoringService()

    window_start = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    window_end = window_start + timedelta(seconds=5)

    service.last_collection_at = window_start

    service.experiments[("experiment-002", "constant")] = {
        "start_time": window_start + timedelta(seconds=2),
        "end_time": window_end,
    }

    service.requests[("experiment-002", "constant")] = {
        "request_count": 10,
        "error_count": 0,
        "latencies": [50.0] * 10,
        "first_request_at": window_start + timedelta(seconds=2),
        "last_request_at": window_start + timedelta(seconds=4),
    }

    monkeypatch.setattr(
        "app.services.monitoring.datetime",
        type(
            "FixedDateTime",
            (),
            {"now": staticmethod(lambda tz=None: window_end)},
        ),
    )

    records = service.collect_metrics(interval_seconds=5.0)

    assert len(records) == 1
    assert records[0]["request_rate"] == 3.33


def test_request_rate_uses_full_experiment_overlap(monkeypatch):
    service = MonitoringService()

    window_start = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    window_end = window_start + timedelta(seconds=5)

    service.last_collection_at = window_start

    service.experiments[("experiment-003", "constant")] = {
        "start_time": window_start,
        "end_time": window_end,
    }

    service.requests[("experiment-003", "constant")] = {
        "request_count": 10,
        "error_count": 0,
        "latencies": [50.0] * 10,
        "first_request_at": window_start,
        "last_request_at": window_start + timedelta(seconds=4),
    }

    monkeypatch.setattr(
        "app.services.monitoring.datetime",
        type(
            "FixedDateTime",
            (),
            {"now": staticmethod(lambda tz=None: window_end)},
        ),
    )

    records = service.collect_metrics(interval_seconds=5.0)

    assert len(records) == 1
    assert records[0]["request_rate"] == 2.0


def test_cpu_and_memory_utilisation_are_stored_as_fractions(monkeypatch):
    service = MonitoringService()

    # Simulate CPU usage of 75% and memory usage of 60%.
    monkeypatch.setattr(
        "app.services.monitoring.psutil.cpu_percent",
        lambda interval=None: 75.0,
    )

    monkeypatch.setattr(
        "app.services.monitoring.psutil.virtual_memory",
        lambda: type("Memory", (), {"percent": 60.0})(),
    )

    # Record a request so that a metrics record is generated.
    service.record_request(
        latency_ms=50.0,
        status_code=200,
        experiment_id="experiment-004",
        scenario="constant",
    )

    records = service.collect_metrics(interval_seconds=5.0)

    assert len(records) == 1
    assert records[0]["cpu_utilisation"] == 0.75
    assert records[0]["memory_utilisation"] == 0.60
    assert 0 <= records[0]["cpu_utilisation"] <= 1
    assert 0 <= records[0]["memory_utilisation"] <= 1
