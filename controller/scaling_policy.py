"""Scaling policies.

- Predictive: uses Endri's forecast to warm up instances before traffic arrives.
- Threshold: the baseline, reacts only to current traffic.

Both change the same setting (Cloud Run min instances) and use the same
capacity numbers, so the comparison is fair.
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

_EPS = 1e-9  # stops tiny rounding errors adding an extra instance


@dataclass(frozen=True)
class PolicyConfig:
    """Settings for the policies."""

    # Requests per second one instance can handle. Must be measured, so no default.
    capacity_per_instance_rps: float

    # Aim to use 60% of each instance (same as Cloud Run's default).
    target_utilisation: float = 0.6

    # Only scale down below 60% x 0.9 = 54% (same rule as Cloud Run).
    scale_down_ratio: float = 0.9

    # Safety margin: add half of the gap between the highest and lowest model.
    uncertainty_weight: float = 0.5

    # Lowest min instances allowed. 0 lets the service scale to zero.
    min_instances_floor: int = 0

    # Highest number of instances allowed (also limits cost).
    max_instances: int = 10

    # Threshold policy: change by this many instances each time.
    threshold_step: int = 1

    # Optional latency limit. If p95 latency goes above it, scale up.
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
    """What a policy recommends, before the guards are applied."""

    strategy: Strategy
    recommendation: Recommendation
    target_min_instances: int
    required_instances: float
    demand_rps: Optional[float]
    utilisation: Optional[float]
    capped_by_max: bool
    reason: str


def required_instances(demand_rps: float, cfg: PolicyConfig) -> float:
    """Instances needed = demand / (capacity per instance x 0.6).
    Example: 85.5 RPS / (20 x 0.6) = 7.1 instances."""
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
    """Warm up enough instances for the forecast.
    Uses whichever is higher: the forecast (plus margin) or the current traffic."""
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
    """Baseline: add or remove one instance based on current traffic.
    utilisation = current requests per second / total capacity"""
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
