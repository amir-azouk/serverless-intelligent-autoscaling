from datetime import datetime, timezone

import pytest

from controller.contracts import (
    MetricsSnapshot,
    MetricsSource,
    PredictionInput,
    Recommendation,
    ServiceConfig,
    Strategy,
)
from controller.scaling_policy import (
    PolicyConfig,
    predictive_policy,
    required_instances,
    threshold_policy,
)

NOW = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)
# 20 RPS/instance is a test value only; the real figure comes from step 4.
CFG = PolicyConfig(capacity_per_instance_rps=20, max_instances=10)


def config(min_instances=1, max_instances=10):
    return ServiceConfig(min_instances=min_instances, max_instances=max_instances, max_concurrency=80)


def prediction(consensus, mlp=None, lstm=None, cnn=None):
    return PredictionInput(
        timestamp=NOW,
        prediction_horizon_seconds=60,
        mlp_prediction=consensus if mlp is None else mlp,
        lstm_prediction=consensus if lstm is None else lstm,
        cnn_prediction=consensus if cnn is None else cnn,
        consensus_prediction=consensus,
    )


def metrics(rate, active=None, p95=None):
    return MetricsSnapshot(
        source=MetricsSource.SIMULATED_WORKLOAD,
        timestamp=NOW,
        interval_seconds=5,
        request_rate=rate,
        active_instances=active,
        p95_latency_ms=p95,
    )


# --- capacity model ---------------------------------------------------------

def test_required_instances_formula():
    # 24 RPS / (20 * 0.6) = 2.0 exactly
    assert required_instances(24, CFG) == pytest.approx(2.0)


def test_exact_multiple_does_not_round_up():
    r = predictive_policy(prediction(24), None, config(min_instances=2), CFG)
    assert r.target_min_instances == 2
    assert r.recommendation is Recommendation.HOLD


@pytest.mark.parametrize("bad", [
    dict(capacity_per_instance_rps=0),
    dict(capacity_per_instance_rps=20, target_utilisation=0.05),
    dict(capacity_per_instance_rps=20, scale_down_ratio=1.0),
    dict(capacity_per_instance_rps=20, min_instances_floor=5, max_instances=3),
])
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        PolicyConfig(**bad)


# --- predictive policy ------------------------------------------------------

def test_predictive_scales_up_before_spike():
    # Load is low now (5 RPS) but 85.5 RPS is forecast.
    r = predictive_policy(prediction(85.5), metrics(5), config(min_instances=1), CFG)
    assert r.strategy is Strategy.PREDICTIVE
    assert r.recommendation is Recommendation.SCALE_UP
    assert r.target_min_instances == 8  # 85.5 / 12 = 7.1 -> 8
    assert "forecast" in r.reason


def test_expert_disagreement_adds_margin():
    agree = predictive_policy(prediction(60), None, config(), CFG)
    disagree = predictive_policy(prediction(60, mlp=40, lstm=80, cnn=60), None, config(), CFG)
    # spread 40 * weight 0.5 = +20 RPS
    assert disagree.demand_rps == pytest.approx(80)
    assert disagree.target_min_instances > agree.target_min_instances


def test_zero_uncertainty_weight_trusts_consensus():
    cfg = PolicyConfig(capacity_per_instance_rps=20, uncertainty_weight=0)
    r = predictive_policy(prediction(60, mlp=40, lstm=80, cnn=60), None, config(), cfg)
    assert r.demand_rps == pytest.approx(60)


def test_observed_load_wins_when_forecast_lags():
    r = predictive_policy(prediction(10), metrics(50), config(), CFG)
    assert r.demand_rps == pytest.approx(50)
    assert r.target_min_instances == 5  # 50 / 12 = 4.2 -> 5
    assert "observed load" in r.reason


def test_predictive_scales_down_to_zero_when_quiet():
    r = predictive_policy(prediction(0), metrics(0), config(min_instances=3), CFG)
    assert r.recommendation is Recommendation.SCALE_DOWN
    assert r.target_min_instances == 0


def test_predictive_respects_floor():
    cfg = PolicyConfig(capacity_per_instance_rps=20, min_instances_floor=1)
    r = predictive_policy(prediction(0), None, config(min_instances=1), cfg)
    assert r.target_min_instances == 1
    assert r.recommendation is Recommendation.HOLD


def test_predictive_capped_at_max():
    r = predictive_policy(prediction(500), None, config(), CFG)
    assert r.target_min_instances == 10
    assert r.capped_by_max
    assert "capped" in r.reason


# --- threshold baseline -----------------------------------------------------

def test_threshold_ignores_forecast_and_holds_before_spike():
    # Same situation as test_predictive_scales_up_before_spike: the baseline
    # only sees 5 RPS (25% utilisation), so it even scales DOWN just before
    # the spike arrives. This is the weakness predictive scaling targets.
    r = threshold_policy(metrics(5, active=1), config(min_instances=1), CFG)
    assert r.recommendation is Recommendation.SCALE_DOWN
    assert r.target_min_instances == 0


def test_threshold_scales_up_one_step_when_hot():
    # 20 RPS on 1 instance = 100% > 60%
    r = threshold_policy(metrics(20, active=1), config(min_instances=1), CFG)
    assert r.recommendation is Recommendation.SCALE_UP
    assert r.target_min_instances == 2
    assert r.utilisation == pytest.approx(1.0)


def test_threshold_holds_inside_hysteresis_band():
    # 2 instances * 20 = 40 RPS capacity; 23 RPS = 57.5%, between 54% and 60%
    r = threshold_policy(metrics(23, active=2), config(min_instances=2), CFG)
    assert r.recommendation is Recommendation.HOLD


def test_threshold_scales_down_below_band():
    # 2 instances, 10 RPS = 25% < 54%
    r = threshold_policy(metrics(10, active=2), config(min_instances=2), CFG)
    assert r.recommendation is Recommendation.SCALE_DOWN
    assert r.target_min_instances == 1


def test_threshold_does_not_go_below_floor():
    r = threshold_policy(metrics(0, active=0), config(min_instances=0), CFG)
    assert r.target_min_instances == 0
    assert r.recommendation is Recommendation.HOLD


def test_threshold_latency_slo_triggers_scale_up():
    cfg = PolicyConfig(capacity_per_instance_rps=20, latency_slo_p95_ms=500)
    # utilisation is fine (50% < 54%) but p95 is bad
    r = threshold_policy(metrics(20, active=2, p95=900), config(min_instances=2), cfg)
    assert r.recommendation is Recommendation.SCALE_UP
    assert "SLO" in r.reason


def test_threshold_capped_at_max():
    r = threshold_policy(metrics(500, active=10), config(min_instances=10), CFG)
    assert r.target_min_instances == 10
    assert r.capped_by_max
    assert r.recommendation is Recommendation.HOLD


def test_threshold_without_instance_count_uses_current_min():
    # Local runs have no Cloud Run instance count: assume current min (at least 1).
    r = threshold_policy(metrics(20), config(min_instances=2), CFG)
    assert r.utilisation == pytest.approx(0.5)
