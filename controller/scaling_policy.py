"""Scaling policies: predictive (consensus forecast) and threshold (reactive baseline).

Both policies control the same Cloud Run knob, the service-level minimum
instance count, and use the same capacity model. The only difference between
them is *what* they look at:

* predictive  -> the consensus forecast for the next horizon (plus current load)
* threshold   -> only what has already happened (observed utilisation / latency)

That keeps the comparison fair: any difference in latency or cost comes from
predicting versus reacting, not from different knobs or capacity numbers.

Policies here are pure functions: no cloud calls, no clocks, no state. Cooldown,
anti-flapping and cost caps are applied afterwards (step 3), so the raw
recommendation and the guarded decision can both be logged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from controller.contracts import (
    MetricsSnapshot,
    PredictionInput,
    Recommendation,
    ServiceConfig,
    Strategy,
)

_EPS = 1e-9  # avoids ceil(2.0000000001) == 3 from float rounding


@dataclass(frozen=True)
class PolicyConfig:
    """Tunable parameters. Defaults are justified in STEP2_GUIDE.md."""

    # Sustainable requests/second for ONE instance at the target latency.
    # No default on purpose: it must be measured with a single-instance load
    # test of the real backend (step 4), not guessed.
    capacity_per_instance_rps: float

    # Fraction of capacity we plan to use. 0.6 = Cloud Run's own default CPU and
    # concurrency target, so our controller and the native autoscaler aim for
    # the same utilisation instead of fighting each other.
    target_utilisation: float = 0.6

    # Scale in only when utilisation falls below target * ratio. 0.9 mirrors
    # Cloud Run's rule of only reducing instances when utilisation is >10% below
    # target (i.e. below 54% at the default 60%). The gap is the hysteresis band.
    scale_down_ratio: float = 0.9

    # Extra demand added per unit of expert disagreement (max - min of MLP, LSTM,
    # CNN). 0 = trust the consensus fully; 1 = plan for the most pessimistic
    # expert. 0.5 is a neutral midpoint; evaluated as a sensitivity parameter.
    uncertainty_weight: float = 0.5

    # Lowest min-instances the controller may set. 0 keeps serverless
    # scale-to-zero, which is the cheapest baseline.
    min_instances_floor: int = 0

    # Cloud Run max instances for the experiment. Also a hard cost ceiling.
    max_instances: int = 10

    # Threshold baseline: change min-instances by this many per decision.
    threshold_step: int = 1

    # Optional p95 latency objective. If observed p95 exceeds it, the threshold
    # baseline scales up even when utilisation looks fine.
    latency_slo_p95_ms: Optional[float] = None

    def __post_init__(self) -> None:
        if self.capacity_per_instance_rps <= 0:
            raise ValueError("capacity_per_instance_rps must be > 0 (measure it in step 4)")
        if not 0.1 <= self.target_utilisation <= 0.95:
            raise ValueError("target_utilisation must be between 0.1 and 0.95 (Cloud Run's range)")
        if not 0 < self.scale_down_ratio < 1:
            raise ValueError("scale_down_ratio must be between 0 and 1")
        if self.uncertainty_weight < 0:
            raise ValueError("uncertainty_weight must be >= 0")
        if self.min_instances_floor < 0 or self.max_instances < 1:
            raise ValueError("invalid instance bounds")
        if self.min_instances_floor > self.max_instances:
            raise ValueError("min_instances_floor cannot exceed max_instances")
        if self.threshold_step < 1:
            raise ValueError("threshold_step must be >= 1")


@dataclass(frozen=True)
class PolicyResult:
    """Raw output of a policy, before cooldown / anti-flapping / cost guards."""

    strategy: Strategy
    recommendation: Recommendation
    target_min_instances: int
    required_instances: float
    demand_rps: Optional[float]
    utilisation: Optional[float]
    capped_by_max: bool
    reason: str


def required_instances(demand_rps: float, cfg: PolicyConfig) -> float:
    """Instances needed so each runs at target utilisation.

    required = demand / (capacity_per_instance * target_utilisation)

    e.g. 85.5 RPS, 20 RPS/instance, 0.6 target -> 85.5 / 12 = 7.1 instances.
    """
    if demand_rps < 0:
        raise ValueError("demand_rps cannot be negative")
    return demand_rps / (cfg.capacity_per_instance_rps * cfg.target_utilisation)


def _clamp(value: int, cfg: PolicyConfig) -> int:
    return max(cfg.min_instances_floor, min(value, cfg.max_instances))


def _direction(current_min: int, target_min: int) -> Recommendation:
    if target_min > current_min:
        return Recommendation.SCALE_UP
    if target_min < current_min:
        return Recommendation.SCALE_DOWN
    return Recommendation.HOLD


def predictive_policy(
    prediction: PredictionInput,
    metrics: Optional[MetricsSnapshot],
    current: ServiceConfig,
    cfg: PolicyConfig,
) -> PolicyResult:
    """Set min-instances so capacity is already warm for the forecast demand.

    demand = max(consensus + uncertainty_weight * expert_spread, observed_rate)

    Taking the max with the observed rate means a forecast that lags reality
    can never pull the floor below the load we are already serving.
    """
    margin = cfg.uncertainty_weight * prediction.expert_spread
    forecast = prediction.consensus_prediction + margin
    observed = metrics.request_rate if metrics is not None else None
    demand = max(forecast, observed or 0.0)

    req = required_instances(demand, cfg)
    raw_target = math.ceil(req - _EPS)
    target = _clamp(raw_target, cfg)
    capped = raw_target > cfg.max_instances
    rec = _direction(current.min_instances, target)

    driver = "forecast" if forecast >= (observed or 0.0) else "observed load"
    reason = (
        f"Demand {demand:.1f} RPS ({driver}; consensus {prediction.consensus_prediction:.1f} "
        f"+ uncertainty margin {margin:.1f}"
        + (f", observed {observed:.1f}" if observed is not None else "")
        + f") needs {req:.2f} instances at {cfg.target_utilisation:.0%} of "
        f"{cfg.capacity_per_instance_rps:g} RPS/instance; min-instances {current.min_instances} -> {target}"
        + (f" (capped at max {cfg.max_instances})" if capped else "")
    )
    return PolicyResult(
        strategy=Strategy.PREDICTIVE,
        recommendation=rec,
        target_min_instances=target,
        required_instances=req,
        demand_rps=demand,
        utilisation=None,
        capped_by_max=capped,
        reason=reason,
    )


def threshold_policy(
    metrics: MetricsSnapshot,
    current: ServiceConfig,
    cfg: PolicyConfig,
) -> PolicyResult:
    """Reactive baseline: step min-instances up or down from observed utilisation.

    utilisation = observed_rate / (serving_instances * capacity_per_instance)

    The request-rate signal is used (not CPU) because it exists for both local
    simulated runs and Cloud Run, and it is the same signal the predictive
    policy uses, so the comparison isolates predicting vs reacting.
    """
    if metrics.request_rate is None:
        raise ValueError("threshold policy needs a request_rate (the service skips null-rate rows)")
    serving = metrics.active_instances or max(current.min_instances, 1)
    utilisation = metrics.request_rate / (serving * cfg.capacity_per_instance_rps)
    down_threshold = cfg.target_utilisation * cfg.scale_down_ratio
    slo_breached = (
        cfg.latency_slo_p95_ms is not None
        and metrics.p95_latency_ms is not None
        and metrics.p95_latency_ms > cfg.latency_slo_p95_ms
    )

    if utilisation > cfg.target_utilisation or slo_breached:
        raw_target = current.min_instances + cfg.threshold_step
        why = (
            f"p95 latency {metrics.p95_latency_ms:.0f} ms > SLO {cfg.latency_slo_p95_ms:.0f} ms"
            if slo_breached and utilisation <= cfg.target_utilisation
            else f"utilisation {utilisation:.0%} > target {cfg.target_utilisation:.0%}"
        )
    elif utilisation < down_threshold:
        raw_target = current.min_instances - cfg.threshold_step
        why = f"utilisation {utilisation:.0%} < scale-in threshold {down_threshold:.0%}"
    else:
        raw_target = current.min_instances
        why = f"utilisation {utilisation:.0%} within band {down_threshold:.0%}-{cfg.target_utilisation:.0%}"

    target = _clamp(raw_target, cfg)
    capped = raw_target > cfg.max_instances
    rec = _direction(current.min_instances, target)
    req = required_instances(metrics.request_rate, cfg)

    reason = (
        f"Observed {metrics.request_rate:.1f} RPS on {serving} instance(s): {why}; "
        f"min-instances {current.min_instances} -> {target}"
        + (f" (capped at max {cfg.max_instances})" if capped else "")
        + (f" (already at floor {cfg.min_instances_floor})"
           if raw_target < cfg.min_instances_floor else "")
    )
    return PolicyResult(
        strategy=Strategy.THRESHOLD,
        recommendation=rec,
        target_min_instances=target,
        required_instances=req,
        demand_rps=metrics.request_rate,
        utilisation=utilisation,
        capped_by_max=capped,
        reason=reason,
    )
