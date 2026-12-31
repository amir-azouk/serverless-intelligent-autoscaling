import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from controller.contracts import Strategy
from controller.mock_predictions import build_prediction, oracle_forecast
from controller.service import Controller, create_app
from controller.settings import Settings

T0 = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, start=T0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


def settings(**kw):
    base = Settings(
        service_name="intelligent-autoscaling-api", strategy=Strategy.PREDICTIVE,
        capacity_per_instance_rps=20, prediction_url=None, poll_interval_s=5,
        prediction_window=12, prediction_input_interval_s=5,
        prediction_input_source="simulated_workload", experiment_id=None,
        initial_min_instances=0, max_instances=10, max_concurrency=80, dry_run=True,
        decision_log_path=None, budget_usd=10, planned_hours=100, vcpu=1, memory_gib=0.5,
    )
    return replace(base, **kw)


def prediction_json(rate, at):
    return {"timestamp": at.isoformat(), "prediction_horizon_seconds": 60,
            "mlp_prediction": rate, "lstm_prediction": rate, "cnn_prediction": rate,
            "consensus_prediction": rate}


def metrics_json(rate, at, active=1):
    return {"source": "simulated_workload", "timestamp": at.isoformat(), "interval_seconds": 5,
            "request_rate": rate, "active_instances": active}


@pytest.fixture
def clock():
    return FakeClock()


def client_for(s, clock):
    return TestClient(create_app(Controller(s, clock=clock)))


def test_health_reports_dry_run(clock):
    with client_for(settings(), clock) as c:
        assert c.get("/health").json() == {"status": "ok", "strategy": "predictive", "dry_run": True}


def test_no_decision_yet_returns_404(clock):
    with client_for(settings(), clock) as c:
        assert c.get("/decisions/latest").status_code == 404


def test_prediction_produces_decision_for_dashboard(clock):
    with client_for(settings(), clock) as c:
        r = c.post("/predictions", json=prediction_json(48, T0))
        assert r.status_code == 200
        latest = c.get("/decisions/latest").json()
        assert latest["minimum_instances_target"] == 4  # 48 / 12
        assert latest["blocked_by"] == ["dry_run"]
        assert latest["apply"]["status"] == "not_attempted"
        assert c.get("/stats").json()["current_config"]["min_instances"] == 4


def test_invalid_prediction_rejected_with_422(clock):
    with client_for(settings(), clock) as c:
        bad = prediction_json(48, T0) | {"consensus_prediction": -5}
        assert c.post("/predictions", json=bad).status_code == 422
        assert c.get("/decisions/latest").status_code == 404


def test_history_and_cooldown_through_http(clock):
    with client_for(settings(), clock) as c:
        c.post("/predictions", json=prediction_json(24, clock()))
        clock.advance(5)
        c.post("/predictions", json=prediction_json(60, clock()))
        clock.advance(5)
        c.post("/predictions", json=prediction_json(0, clock()))
        history = c.get("/decisions").json()
        # Scaling up is immediate, scaling down waits.
        assert [d["minimum_instances_target"] for d in history] == [2, 5, 5]
        assert "cooldown" not in history[1]["blocked_by"]
        assert "anti_flapping" in history[-1]["blocked_by"]


def test_threshold_strategy_decides_on_metrics_only(clock):
    with client_for(settings(strategy=Strategy.THRESHOLD, initial_min_instances=1), clock) as c:
        assert c.post("/predictions", json=prediction_json(500, T0)).json() is None
        d = c.post("/metrics", json=metrics_json(20, T0)).json()
        assert d["strategy"] == "threshold"
        assert d["minimum_instances_target"] == 2
        assert d["predicted_request_rate"] is None


def test_stale_metrics_are_ignored(clock):
    s = settings()
    ctrl = Controller(s, clock=clock)
    with TestClient(create_app(ctrl)) as c:
        c.post("/metrics", json=metrics_json(100, T0))
        clock.advance(60)  # 5 s interval -> metrics older than 15 s are stale
        d = c.post("/predictions", json=prediction_json(10, clock())).json()
        assert d["observed_request_rate"] is None


def test_decision_log_is_json_lines(clock, tmp_path):
    path = tmp_path / "decisions.jsonl"
    with client_for(settings(decision_log_path=str(path)), clock) as c:
        c.post("/predictions", json=prediction_json(24, T0))
        clock.advance(5)
        c.post("/predictions", json=prediction_json(24, clock()))
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["strategy"] == "predictive"


def test_live_mode_refused_until_step_6():
    with pytest.raises(RuntimeError, match="DRY_RUN"):
        Controller(settings(dry_run=False))


def test_missing_capacity_refused():
    with pytest.raises(RuntimeError, match="CAPACITY_PER_INSTANCE_RPS"):
        Controller(settings(capacity_per_instance_rps=None))


def test_dry_run_is_default_from_env(monkeypatch):
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setenv("CAPACITY_PER_INSTANCE_RPS", "20")
    assert Settings.from_env().dry_run is True
    monkeypatch.setenv("DRY_RUN", "false")
    assert Settings.from_env().dry_run is False


# Mock prediction server
def test_mock_oracle_sees_spike_coming():
    # spike scenario, 300 s: peak between 120 s and 180 s.
    before = oracle_forecast("spike", 60, 300, 5, 60)    # window 60-119 s: no spike yet
    entering = oracle_forecast("spike", 90, 300, 5, 60)  # window 90-149 s: half spike
    assert before == pytest.approx(5)
    assert entering == pytest.approx(32.5)


def test_mock_prediction_is_labelled_and_valid():
    p = build_prediction(T0, 50)
    assert p.model_version == "mock-oracle"
    assert p.mlp_prediction < p.cnn_prediction < p.lstm_prediction
    assert p.consensus_prediction == pytest.approx(50 * 1.006, abs=0.01)


# Rows sent to Endri's prediction API
from pydantic import ValidationError  # noqa: E402

from controller.contracts import PredictionRequest  # noqa: E402
from controller.mock_predictions import app as mock_app  # noqa: E402


def test_window_needs_12_matching_rows(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        for i in range(11):
            c.post("/metrics", json=metrics_json(10 + i, T0 + timedelta(seconds=5 * i)))
        assert ctrl.prediction_request() is None
        # a 60 s Cloud Monitoring row must not enter the 5 s model window
        cloud = metrics_json(99, T0 + timedelta(seconds=56)) | {
            "source": "cloud_monitoring", "interval_seconds": 60}
        c.post("/metrics", json=cloud)
        assert ctrl.prediction_request() is None
        c.post("/metrics", json=metrics_json(21, T0 + timedelta(seconds=55)))
        req = ctrl.prediction_request()
        assert req is not None and len(req.observations) == 12
        assert [o.request_rate for o in req.observations][0] == 10
        assert all(o.source.value == "simulated_workload" for o in req.observations)
        assert c.get("/stats").json()["prediction_window"] == "12/12"


def test_window_keeps_only_latest_12(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        for i in range(20):
            c.post("/metrics", json=metrics_json(i, T0 + timedelta(seconds=5 * i)))
        req = ctrl.prediction_request()
        assert [o.request_rate for o in req.observations] == list(range(8, 20))


def test_no_prediction_when_metrics_stop_arriving(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        for i in range(12):
            c.post("/metrics", json=metrics_json(10, T0 + timedelta(seconds=5 * i)))
        clock.advance(55)  # newest row is fresh
        assert ctrl.prediction_request() is not None
        clock.advance(20)  # no new rows for 20 s
        assert ctrl.prediction_request() is None


def test_new_experiment_starts_with_empty_window(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        for i in range(12):
            c.post("/metrics", json=metrics_json(10, T0 + timedelta(seconds=5 * i)) | {"experiment_id": "run-1"})
        assert ctrl.prediction_request() is not None
        c.post("/metrics", json=metrics_json(10, T0 + timedelta(seconds=60)) | {"experiment_id": "run-2"})
        assert ctrl.prediction_request() is None
        assert c.get("/stats").json()["prediction_window"] == "1/12"


def test_new_experiment_resets_instances_cooldown_and_forecast(clock):
    # Independent experiments: nothing from run-1 may affect run-2.
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        c.post("/metrics", json=metrics_json(10, clock()) | {"experiment_id": "run-1"})
        c.post("/predictions", json=prediction_json(60, clock()))  # scale up to 5
        assert ctrl.current.min_instances == 5
        assert ctrl.state.changes_applied == 1

        clock.advance(5)
        c.post("/metrics", json=metrics_json(5, clock()) | {"experiment_id": "run-2"})
        stats = c.get("/stats").json()
        assert stats["experiment_id"] == "run-2"
        assert stats["experiments_started"] == 2
        assert ctrl.current.min_instances == 0          # back to INITIAL_MIN_INSTANCES
        assert ctrl.state.changes_applied == 0          # cooldown history cleared
        assert not ctrl.state.recent_targets            # anti-flapping history cleared
        assert ctrl.latest_prediction is None           # run-1 forecast not reused

        # In run-2 a low forecast scales from 0, not down from 5.
        d = c.post("/predictions", json=prediction_json(10, clock())).json()
        assert d["current_config"]["min_instances"] == 0
        assert d["experiment_id"] == "run-2"
        assert "anti_flapping" not in d["blocked_by"]
        # The decision history is kept for the dashboard.
        assert len(c.get("/decisions").json()) == 2


def test_cooldown_still_works_inside_one_experiment(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        c.post("/metrics", json=metrics_json(10, clock()) | {"experiment_id": "run-1"})
        c.post("/predictions", json=prediction_json(60, clock()))  # -> 5
        clock.advance(5)
        c.post("/metrics", json=metrics_json(10, clock()) | {"experiment_id": "run-1"})
        d = c.post("/predictions", json=prediction_json(0, clock())).json()
        assert d["minimum_instances_target"] == 5
        assert "anti_flapping" in d["blocked_by"]


def test_forecast_from_previous_experiment_is_dropped(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        c.post("/metrics", json=metrics_json(10, clock()) | {"experiment_id": "run-2"})
    from controller.contracts import PredictionInput
    late = PredictionInput.model_validate(prediction_json(60, clock()))
    assert ctrl.on_prediction(late, for_experiment="run-1") is None
    assert ctrl.latest_prediction is None
    assert ctrl.on_prediction(late, for_experiment="run-2") is not None


def _rows(n=3, **override):
    return [metrics_json(1, T0 + timedelta(seconds=5 * i)) | override for i in range(n)]


def test_prediction_request_rejects_mixed_sources():
    rows = _rows()
    rows[1] = rows[1] | {"source": "cloud_monitoring"}
    with pytest.raises(ValidationError):
        PredictionRequest(observations=rows)


def test_prediction_request_rejects_mixed_intervals():
    rows = _rows()
    rows[2] = rows[2] | {"interval_seconds": 60}
    with pytest.raises(ValidationError):
        PredictionRequest(observations=rows)


def test_prediction_request_rejects_unordered_rows():
    with pytest.raises(ValidationError):
        PredictionRequest(observations=list(reversed(_rows())))


def test_mock_endpoint_naive_mode(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "naive")
    body = {"observations": [metrics_json(r, T0 + timedelta(seconds=5 * i))
                             for i, r in enumerate([10] * 6 + [20] * 6)]}
    with TestClient(mock_app) as c:
        r = c.post("/api/v1/predictions", json=body)
    assert r.status_code == 200
    p = r.json()
    assert p["model_version"] == "mock-naive"
    assert p["consensus_prediction"] == pytest.approx(15 * 1.006, abs=0.01)


# Amir's metrics format
def amir_row(at, rate=12.4, interval=5.01):
    """A metrics row in the agreed format."""
    return {
        "timestamp": at.isoformat(),
        "interval_seconds": interval,
        "source": "simulated_workload",
        "request_count": round(rate * interval),
        "request_rate": rate,
        "avg_latency_ms": 51.3,
        "p95_latency_ms": 54.9,
        "error_rate": 0.0,
        "cpu_utilisation": 0.237,     # fraction (psutil percent / 100)
        "memory_utilisation": 0.86,   # fraction
        "active_instances": None,
        "experiment_id": "exp-2026-12-14-spike-predictive",
        "scenario": "spike",
    }


def test_amir_backend_rows_are_accepted_and_fill_window(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        for i in range(12):
            r = c.post("/metrics", json=amir_row(T0 + timedelta(seconds=5 * i),
                                                 interval=[4.99, 5.01, 5.0][i % 3]))
            assert r.status_code == 200, r.text
        req = ctrl.prediction_request()
        assert req is not None and len(req.observations) == 12


def test_percent_utilisation_rejected(clock):
    # 23.7 (a percent) must be rejected; we expect 0.237
    with client_for(settings(), clock) as c:
        assert c.post("/metrics", json=amir_row(T0) | {"cpu_utilisation": 23.7}).status_code == 422


def test_naive_timestamp_rejected(clock):
    with client_for(settings(), clock) as c:
        row = amir_row(T0) | {"timestamp": "2026-12-14T13:00:00"}
        assert c.post("/metrics", json=row).status_code == 422
        pred = prediction_json(10, T0) | {"timestamp": "2026-12-14T13:00:00"}
        assert c.post("/predictions", json=pred).status_code == 422


def test_non_utc_offset_rejected(clock):
    with client_for(settings(), clock) as c:
        row = amir_row(T0) | {"timestamp": "2026-12-14T14:00:00+01:00"}
        assert c.post("/metrics", json=row).status_code == 422


def test_experiment_id_and_scenario_kept(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        c.post("/metrics", json=amir_row(T0))
        d = c.post("/predictions", json=prediction_json(24, T0)).json()
    assert d["experiment_id"] == "exp-2026-12-14-spike-predictive"  # decisions carry it too
    assert ctrl.latest_metrics.experiment_id == "exp-2026-12-14-spike-predictive"
    assert ctrl.latest_metrics.scenario == "spike"


def amir_v4_row(at, cpu=0.237, mem=0.86):
    """A row with all 17 of Amir's fields."""
    return {
        "timestamp": at.isoformat(),
        "interval_seconds": 5.0,
        "source": "simulated_workload",
        "experiment_id": "6f1c2b9e-0d7a-4c55-9a51-2f3e8a1b7c40",
        "scenario": "constant",
        "request_count": 25,
        "request_rate": 5.0,
        "observed_request_span_seconds": 4.8,
        "observed_request_rate": 5.21,
        "first_request_at": (at - timedelta(seconds=4.9)).isoformat(),
        "last_request_at": (at - timedelta(seconds=0.1)).isoformat(),
        "avg_latency_ms": 60.07,
        "p95_latency_ms": 62.33,
        "error_rate": 0.0,
        "cpu_utilisation": cpu,
        "memory_utilisation": mem,
        "active_instances": None,
    }


def test_amir_v4_row_with_all_17_fields_accepted(clock):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        r = c.post("/metrics", json=amir_v4_row(T0))
        assert r.status_code == 200, r.text
    assert ctrl.latest_metrics.observed_request_rate == 5.21


def test_amir_v4_row_with_percent_cpu_still_rejected(clock):
    with client_for(settings(), clock) as c:
        assert c.post("/metrics", json=amir_v4_row(T0, cpu=23.7, mem=86.0)).status_code == 422


# Zero-request rows, null rates and experiment filter
def zero_row(at, **override):
    """A row with no requests."""
    row = amir_v4_row(at) | {
        "request_count": 0, "request_rate": 0.0,
        "observed_request_span_seconds": None, "observed_request_rate": None,
        "first_request_at": None, "last_request_at": None,
        "avg_latency_ms": None, "p95_latency_ms": None, "error_rate": 0.0,
    }
    return row | override


@pytest.mark.parametrize("latency", [None, 0.0])
def test_zero_request_row_accepted_and_counts_in_window(clock, latency):
    ctrl = Controller(settings(), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        for i in range(12):
            at = T0 + timedelta(seconds=5 * i)
            row = zero_row(at, avg_latency_ms=latency, p95_latency_ms=latency) if i % 2 else amir_v4_row(at)
            assert c.post("/metrics", json=row).status_code == 200
        req = ctrl.prediction_request()
    assert req is not None
    assert [o.request_rate for o in req.observations].count(0.0) == 6  # gaps are explicit zeros


def test_threshold_scales_down_on_zero_request_windows(clock):
    with client_for(settings(strategy=Strategy.THRESHOLD, initial_min_instances=2), clock) as c:
        d = c.post("/metrics", json=zero_row(T0)).json()
    assert d["scaling_recommendation"] == "scale_down"
    assert d["observed_request_rate"] == 0.0


def test_null_rate_row_is_stored_but_never_drives_a_decision(clock):
    ctrl = Controller(settings(strategy=Strategy.THRESHOLD, initial_min_instances=1), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        r = c.post("/metrics", json=amir_v4_row(T0) | {"request_rate": None})
        assert r.status_code == 200 and r.json() is None
        stats = c.get("/stats").json()
    assert stats["metrics_rows_ignored"] == 1
    assert stats["decisions"] == 0
    assert ctrl.prediction_request() is None


def test_experiment_filter_ignores_other_experiments(clock):
    mine = "6f1c2b9e-0d7a-4c55-9a51-2f3e8a1b7c40"
    ctrl = Controller(settings(experiment_id=mine), clock=clock)
    with TestClient(create_app(ctrl)) as c:
        c.post("/metrics", json=amir_v4_row(T0) | {"experiment_id": "someone-else"})
        c.post("/metrics", json=amir_v4_row(T0 + timedelta(seconds=5)))
    assert len(ctrl.window) == 1
    assert ctrl.window[0].experiment_id == mine
