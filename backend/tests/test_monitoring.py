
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


def test_active_experiment_records_zero_request_window(monkeypatch):
    service = MonitoringService()

    window_start = datetime(
        2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc
    )
    window_end = window_start + timedelta(seconds=5)

    service.last_collection_at = window_start
    service.experiments[("experiment-005", "constant")] = {
        "start_time": window_start,
        "end_time": None,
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

    record = records[0]
    assert record["experiment_id"] == "experiment-005"
    assert record["scenario"] == "constant"
    assert record["request_count"] == 0
    assert record["request_rate"] == 0.0
    assert record["observed_request_span_seconds"] == 0.0
    assert record["observed_request_rate"] is None
    assert record["first_request_at"] is None
    assert record["last_request_at"] is None
    assert record["avg_latency_ms"] == 0.0
    assert record["p95_latency_ms"] == 0.0
    assert record["error_rate"] == 0.0

def test_active_experiment_records_zero_requests_after_busy_window(
    monkeypatch,
):
    service = MonitoringService()

    window_start = datetime(
        2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc
    )
    window_end = window_start + timedelta(seconds=5)

    clock = {"now": window_end}

    monkeypatch.setattr(
        "app.services.monitoring.datetime",
        type(
            "FixedDateTime",
            (),
            {"now": staticmethod(lambda tz=None: clock["now"])},
        ),
    )

    service.last_collection_at = window_start
    service.experiments[("experiment-006", "constant")] = {
        "start_time": window_start,
        "end_time": None,
    }

    service.record_request(
        latency_ms=50.0,
        status_code=200,
        experiment_id="experiment-006",
        scenario="constant",
    )

    busy_records = service.collect_metrics(interval_seconds=5.0)

    assert len(busy_records) == 1
    assert busy_records[0]["request_count"] == 1

    # Advance to the next five-second collection window.
    clock["now"] = window_end + timedelta(seconds=5)

    quiet_records = service.collect_metrics(interval_seconds=5.0)

    assert len(quiet_records) == 1
    assert quiet_records[0]["request_count"] == 0
    assert quiet_records[0]["request_rate"] == 0.0
    assert quiet_records[0]["first_request_at"] is None
    assert quiet_records[0]["last_request_at"] is None


def test_experiment_outside_collection_window_is_not_recorded(
    monkeypatch,
):
    service = MonitoringService()

    window_start = datetime(
        2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc
    )
    window_end = window_start + timedelta(seconds=5)

    service.last_collection_at = window_start

    # This experiment starts after the collection window ends.
    service.experiments[("experiment-007", "constant")] = {
        "start_time": window_end + timedelta(seconds=1),
        "end_time": None,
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

    assert records == []
