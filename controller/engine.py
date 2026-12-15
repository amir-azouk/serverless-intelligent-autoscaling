"""Decision engine: policy -> anti-flapping -> cost cap -> cooldown -> decision.

This is the single entry point the controller service (step 4) calls every
time a prediction or metrics snapshot arrives. It returns a ScalingDecision
that is logged and shown on the dashboard. It never calls Cloud Run itself:
applying the change is the executor's job (step 6), which fills in `apply`
only after the Admin API confirms.

Order of the guards, and why:
1. Policy        - what capacity the forecast / observation calls for.
2. Anti-flapping - a scale-down cannot go below the highest recent recommendation.
3. Cost cap      - the warm floor may not cost more per hour than the budget allows.
4. Cooldown      - no change at all if the last one was too recent.
5. Dry run       - in dry-run mode the change is logged and simulated, never applied.
Each guard that changes the outcome is recorded in `blocked_by`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from controller.contracts import (
    ApplyResult,
    ApplyStatus,
    Guard,
    MetricsSnapshot,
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
    max_affordable_floor,
)
from controller.scaling_policy import PolicyConfig, predictive_policy, threshold_policy


@dataclass(frozen=True)
class ControllerConfig:
    service: str
    policy: PolicyConfig
    guards: GuardConfig = field(default_factory=GuardConfig)
    shape: InstanceShape = field(default_factory=InstanceShape)
    prices: CloudRunPrices = field(default_factory=CloudRunPrices)
    budget: Optional[CostBudget] = field(default_factory=CostBudget)  # None disables the cost cap
    dry_run: bool = True  # safe default: nothing is applied unless explicitly switched off


def _direction(current: int, target: int) -> str:
    return "up" if target > current else "down"


def decide(
    now: datetime,
    strategy: Strategy,
    current: ServiceConfig,
    cfg: ControllerConfig,
    state: GuardState,
    prediction: Optional[PredictionInput] = None,
    metrics: Optional[MetricsSnapshot] = None,
    experiment_id: Optional[str] = None,
) -> ScalingDecision:
    blocked: list[Guard] = []
    notes: list[str] = []

    # 1. Policy ---------------------------------------------------------------
    if strategy is Strategy.PREDICTIVE:
        if prediction is None:
            raise ValueError("predictive strategy needs a prediction")
        age = abs((now - prediction.timestamp).total_seconds())
        if age > cfg.guards.max_prediction_age_s:
            # Never act on an old forecast: hold the current configuration.
            return _build(
                now, strategy, current, current, cfg, prediction, metrics,
                recommendation=Recommendation.HOLD, recommended=current.min_instances,
                required=None, blocked=[Guard.STALE_INPUT],
                reason=f"Prediction is {age:.0f} s old (limit {cfg.guards.max_prediction_age_s} s); holding",
                experiment_id=experiment_id,
            )
        result = predictive_policy(prediction, metrics, current, cfg.policy)
    else:
        if metrics is None:
            raise ValueError("threshold strategy needs metrics")
        result = threshold_policy(metrics, current, cfg.policy)

    recommended = result.target_min_instances
    target = recommended
    if result.capped_by_max:
        blocked.append(Guard.MAX_INSTANCES)

    # 2. Anti-flapping (scale-down stabilisation) -----------------------------
    state.remember_recommendation(now, recommended, cfg.guards.scale_down_stabilisation_s)
    if target < current.min_instances:
        stable = min(state.stabilised_target(), current.min_instances)
        if stable > target:
            notes.append(f"anti-flapping keeps {stable} (highest target in last "
                         f"{cfg.guards.scale_down_stabilisation_s} s)")
            target = stable
            blocked.append(Guard.ANTI_FLAPPING)

    # 3. Cost cap -------------------------------------------------------------
    if cfg.budget is not None:
        affordable = max_affordable_floor(cfg.budget, cfg.shape, cfg.prices)
        if target > affordable and target > current.min_instances:
            capped = max(affordable, current.min_instances)
            notes.append(f"cost cap ${cfg.budget.max_floor_cost_per_hour_usd:.3f}/h allows "
                         f"at most {affordable} warm instances")
            target = capped
            blocked.append(Guard.COST_CAP)

    # 4. Cooldown -------------------------------------------------------------
    if target != current.min_instances:
        direction = _direction(current.min_instances, target)
        remaining = state.cooldown_remaining_s(now, direction, cfg.guards)
        if remaining > 0:
            notes.append(f"cooldown: {remaining:.0f} s left before scaling {direction}")
            target = current.min_instances
            blocked.append(Guard.COOLDOWN)

    # 5. Dry run --------------------------------------------------------------
    if target != current.min_instances and cfg.dry_run:
        blocked.append(Guard.DRY_RUN)
        notes.append("dry run: not applied")
        # Simulate the change so cooldown behaves as it would live.
        state.record_change(now, _direction(current.min_instances, target))

    target_config = current.model_copy(update={"min_instances": target})
    reason = result.reason + ("; " + "; ".join(notes) if notes else "")
    return _build(
        now, strategy, current, target_config, cfg, prediction, metrics,
        recommendation=result.recommendation, recommended=recommended,
        required=result.required_instances, blocked=blocked, reason=reason,
        experiment_id=experiment_id,
    )


def _build(
    now: datetime,
    strategy: Strategy,
    current: ServiceConfig,
    target: ServiceConfig,
    cfg: ControllerConfig,
    prediction: Optional[PredictionInput],
    metrics: Optional[MetricsSnapshot],
    *,
    recommendation: Recommendation,
    recommended: int,
    required: Optional[float],
    blocked: list[Guard],
    reason: str,
    experiment_id: Optional[str] = None,
) -> ScalingDecision:
    return ScalingDecision(
        timestamp=now,
        predicted_request_rate=prediction.consensus_prediction if prediction else None,
        scaling_recommendation=recommendation,
        reason=reason,
        minimum_instances_target=target.min_instances,
        decision_id=f"{strategy.value}-{now:%Y%m%dT%H%M%S%fZ}",
        strategy=strategy,
        service=cfg.service,
        experiment_id=experiment_id or (metrics.experiment_id if metrics else None),
        observed_request_rate=metrics.request_rate if metrics else None,
        metrics_source=metrics.source if metrics else None,
        required_instances=required,
        recommended_min_instances=recommended,
        current_config=current,
        target_config=target,
        blocked_by=blocked,
        estimated_hourly_cost_usd=round(floor_cost_per_hour(target.min_instances, cfg.shape, cfg.prices), 6),
        apply=ApplyResult(status=ApplyStatus.NOT_ATTEMPTED),
    )
