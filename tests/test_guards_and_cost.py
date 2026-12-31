from datetime import datetime, timedelta, timezone

import pytest

from controller.contracts import (
    Guard,
    MetricsSnapshot,
    MetricsSource,
    PredictionInput,
    Recommendation,
    ScalingDecision,
    ServiceConfig,
    Strategy,
)
from controller.cooldown import GuardConfig, GuardState
from controller.cost_estimator import (
    CloudRunPrices,
    CostBudget,
    InstanceShape,
    floor_cost_per_hour,
    idle_cost_per_instance_hour,
    max_affordable_floor,
    run_cost_usd,
)
from controller.engine import ControllerConfig, decide
from controller.scaling_policy import PolicyConfig

T0 = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)
POLICY = PolicyConfig(capacity_per_instance_rps=20, max_instances=10)


def cfg(**kw):
    base = dict(service="intelligent-autoscaling-api", policy=POLICY)
    base.update(kw)
    return ControllerConfig(**base)


def svc(min_instances):
    return ServiceConfig(min_instances=min_instances, max_instances=10, max_concurrency=80)


def pred(rate, at):
    return PredictionInput(timestamp=at, prediction_horizon_seconds=60, mlp_prediction=rate,
                           lstm_prediction=rate, cnn_prediction=rate, consensus_prediction=rate)


def obs(rate, at, active=None):
    return MetricsSnapshot(source=MetricsSource.SIMULATED_WORKLOAD, timestamp=at,
                           interval_seconds=5, request_rate=rate, active_instances=active)


def replay(rates, config, strategy=Strategy.PREDICTIVE, start_min=0, step_s=5):
    """Feed one forecast every `step_s` seconds and carry the (simulated) config forward."""
    state, current, out = GuardState(), svc(start_min), []
    for i, r in enumerate(rates):
        now = T0 + timedelta(seconds=i * step_s)
        d = decide(now, strategy, current, config, state,
                   prediction=pred(r, now), metrics=obs(r, now, active=max(current.min_instances, 1)))
        out.append(d)
        current = d.target_config
    return out, state


# Cost model
def test_idle_cost_per_instance_hour():
    # (1 vCPU * 0.0000025 + 0.5 GiB * 0.0000025) * 3600 = 0.0135
    assert idle_cost_per_instance_hour(InstanceShape(), CloudRunPrices()) == pytest.approx(0.0135)


def test_floor_cost_scales_linearly():
    assert floor_cost_per_hour(4, InstanceShape(), CloudRunPrices()) == pytest.approx(0.054)


def test_budget_gives_affordable_floor():
    # $10 / 100 h = $0.10/h -> 0.10 / 0.0135 = 7.4 -> 7 instances
    assert max_affordable_floor(CostBudget(), InstanceShape(), CloudRunPrices()) == 7


def test_run_cost_active_vs_idle():
    shape, prices = InstanceShape(), CloudRunPrices()
    active = run_cost_usd(3600, 0, shape, prices)
    idle = run_cost_usd(0, 3600, shape, prices)
    assert active > idle  # serving costs more than waiting
    assert idle == pytest.approx(0.0135)


# Cooldown
def test_first_change_is_allowed_and_simulated_in_dry_run():
    state = GuardState()
    d = decide(T0, Strategy.PREDICTIVE, svc(0), cfg(), state, prediction=pred(85.5, T0))
    assert d.minimum_instances_target == 7  # policy wants 8, cost cap allows 7
    assert d.recommended_min_instances == 8
    assert Guard.COST_CAP in d.blocked_by and Guard.DRY_RUN in d.blocked_by
    assert state.changes_applied == 1
    ScalingDecision.model_validate(d.model_dump())  # still a valid contract message


def test_second_scale_up_is_not_delayed_by_default():
    # A spike right after a small scale-up must get its instances straight away.
    state = GuardState()
    c = cfg(budget=None)
    decide(T0, Strategy.PREDICTIVE, svc(0), c, state, prediction=pred(24, T0))  # -> 2
    t = T0 + timedelta(seconds=5)
    d = decide(t, Strategy.PREDICTIVE, svc(2), c, state, prediction=pred(60, t))
    assert d.minimum_instances_target == 5
    assert Guard.COOLDOWN not in d.blocked_by


def test_scale_up_cooldown_still_works_when_configured():
    state = GuardState()
    c = cfg(budget=None, guards=GuardConfig(scale_up_cooldown_s=60))
    decide(T0, Strategy.PREDICTIVE, svc(0), c, state, prediction=pred(24, T0))  # -> 2
    t = T0 + timedelta(seconds=30)
    d = decide(t, Strategy.PREDICTIVE, svc(2), c, state, prediction=pred(60, t))
    assert d.recommended_min_instances == 5
    assert d.minimum_instances_target == 2
    assert Guard.COOLDOWN in d.blocked_by
    assert "30 s left" in d.reason
    t = T0 + timedelta(seconds=60)
    d = decide(t, Strategy.PREDICTIVE, svc(2), c, state, prediction=pred(60, t))
    assert d.minimum_instances_target == 5


def test_spike_after_small_scale_up_is_not_missed():
    # Replays the 31 Dec run: 5 rps, then a 40 rps spike 5 s later, then back to 5.
    out, state = replay([5, 40, 40, 40, 5, 5, 5], cfg(budget=None))
    targets = [d.minimum_instances_target for d in out]
    assert targets[1] == 4  # 40 / (20 * 0.6) = 3.3 -> 4, no cooldown wait
    assert targets[-1] == 4  # scale-down still held by anti-flapping and cooldown
    assert state.direction_reversals == 0


def test_scale_down_cooldown_is_longer_than_scale_up():
    state = GuardState()
    c = cfg(budget=None)
    decide(T0, Strategy.PREDICTIVE, svc(0), c, state, prediction=pred(60, T0))  # -> 5
    t = T0 + timedelta(seconds=120)
    d = decide(t, Strategy.PREDICTIVE, svc(5), c, state, prediction=pred(0, t))
    assert d.minimum_instances_target == 5  # blocked: anti-flapping and/or cooldown
    assert d.scaling_recommendation is Recommendation.SCALE_DOWN


def test_stale_prediction_holds():
    state = GuardState()
    old = T0 - timedelta(seconds=30)
    d = decide(T0, Strategy.PREDICTIVE, svc(2), cfg(), state, prediction=pred(200, old))
    assert d.blocked_by == [Guard.STALE_INPUT]
    assert d.minimum_instances_target == 2
    assert d.scaling_recommendation is Recommendation.HOLD
    assert state.changes_applied == 0


# Anti-flapping
def test_brief_dip_does_not_scale_down():
    # High forecast, one low reading, high again: the floor must not drop.
    c = cfg(budget=None, guards=GuardConfig(scale_down_cooldown_s=0))
    rates = [60] * 13 + [5] + [60] * 3
    decisions, state = replay(rates, c)
    assert all(d.minimum_instances_target == 5 for d in decisions)
    dip = decisions[13]
    assert Guard.ANTI_FLAPPING in dip.blocked_by


def test_bursty_load_flaps_without_guards_but_not_with_them():
    # Bursty traffic: 5 and 30 RPS, switching every 5 s, for 10 min.
    rates = [5 if (i // 1) % 2 == 0 else 30 for i in range(120)]
    no_guards = cfg(budget=None, guards=GuardConfig(
        scale_up_cooldown_s=0, scale_down_cooldown_s=0, scale_down_stabilisation_s=0))
    _, naive = replay(rates, no_guards)
    _, guarded = replay(rates, cfg(budget=None))
    assert naive.changes_applied > 100
    assert naive.direction_reversals > 100
    assert guarded.changes_applied <= 2
    assert guarded.direction_reversals == 0


def test_sustained_drop_eventually_scales_down():
    c = cfg(budget=None)
    rates = [60] * 12 + [0] * 120  # 1 min high, then 10 min idle
    decisions, _ = replay(rates, c)
    assert decisions[0].minimum_instances_target == 5
    assert decisions[-1].minimum_instances_target == 0
    first_down = next(i for i, d in enumerate(decisions) if d.minimum_instances_target == 0)
    # not before the 300 s cooldown
    assert first_down * 5 >= 300


# Threshold baseline through the same guards
def test_threshold_strategy_uses_same_guards():
    state = GuardState()
    d = decide(T0, Strategy.THRESHOLD, svc(1), cfg(), state, metrics=obs(20, T0, active=1))
    assert d.strategy is Strategy.THRESHOLD
    assert d.predicted_request_rate is None
    assert d.minimum_instances_target == 2
    t = T0 + timedelta(seconds=10)
    d = decide(t, Strategy.THRESHOLD, svc(2), cfg(), state, metrics=obs(40, t, active=2))
    assert d.minimum_instances_target > 2  # scale-up is not delayed
    up = d.minimum_instances_target
    t = T0 + timedelta(seconds=20)
    d = decide(t, Strategy.THRESHOLD, svc(up), cfg(), state, metrics=obs(1, t, active=up))
    assert d.minimum_instances_target == up  # scale-down is held
    assert Guard.ANTI_FLAPPING in d.blocked_by


# Live mode
def test_live_mode_leaves_state_to_the_executor():
    state = GuardState()
    d = decide(T0, Strategy.PREDICTIVE, svc(0), cfg(dry_run=False, budget=None), state,
               prediction=pred(24, T0))
    assert d.minimum_instances_target == 2
    assert Guard.DRY_RUN not in d.blocked_by
    assert d.apply.status.value == "not_attempted"  # set later when Cloud Run is connected
    assert state.changes_applied == 0  # only set when Cloud Run confirms
