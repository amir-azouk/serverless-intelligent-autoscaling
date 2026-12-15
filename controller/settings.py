"""Controller configuration from environment variables.

Environment variables (not a config file baked into the image) because the
same image runs locally, in CI and on Cloud Run, and Cloud Run sets service
configuration as env vars. Nothing secret lives here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from controller.contracts import ServiceConfig, Strategy
from controller.cooldown import GuardConfig
from controller.cost_estimator import CostBudget, InstanceShape
from controller.engine import ControllerConfig
from controller.scaling_policy import PolicyConfig


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    service_name: str
    strategy: Strategy
    capacity_per_instance_rps: Optional[float]
    prediction_url: Optional[str]
    poll_interval_s: float
    prediction_window: int
    prediction_input_interval_s: int
    prediction_input_source: str
    experiment_id: Optional[str]
    initial_min_instances: int
    max_instances: int
    max_concurrency: int
    dry_run: bool
    decision_log_path: Optional[str]
    budget_usd: float
    planned_hours: float
    vcpu: float
    memory_gib: float

    @classmethod
    def from_env(cls) -> "Settings":
        cap = _env("CAPACITY_PER_INSTANCE_RPS")
        return cls(
            service_name=_env("SERVICE_NAME", "intelligent-autoscaling-api"),
            strategy=Strategy(_env("STRATEGY", "predictive")),
            capacity_per_instance_rps=float(cap) if cap else None,
            prediction_url=_env("PREDICTION_URL"),
            poll_interval_s=float(_env("POLL_INTERVAL_S", "5")),
            # Agreed with Endri: 12 x 5 s simulated observations per prediction request.
            prediction_window=int(_env("PREDICTION_WINDOW", "12")),
            prediction_input_interval_s=int(_env("PREDICTION_INPUT_INTERVAL_S", "5")),
            prediction_input_source=_env("PREDICTION_INPUT_SOURCE", "simulated_workload"),
            # If set, only metrics rows from this experiment are used (Amir's monitoring
            # emits one row per experiment per window).
            experiment_id=_env("EXPERIMENT_ID"),
            initial_min_instances=int(_env("INITIAL_MIN_INSTANCES", "0")),
            max_instances=int(_env("MAX_INSTANCES", "10")),
            max_concurrency=int(_env("MAX_CONCURRENCY", "80")),
            # Safe by default: only the exact opt-out "DRY_RUN=false" allows live changes.
            dry_run=_bool("DRY_RUN", True),
            decision_log_path=_env("DECISION_LOG_PATH"),
            budget_usd=float(_env("BUDGET_USD", "10")),
            planned_hours=float(_env("PLANNED_HOURS", "100")),
            vcpu=float(_env("INSTANCE_VCPU", "1")),
            memory_gib=float(_env("INSTANCE_MEMORY_GIB", "0.5")),
        )

    def controller_config(self) -> ControllerConfig:
        if self.capacity_per_instance_rps is None:
            raise RuntimeError(
                "CAPACITY_PER_INSTANCE_RPS is not set. Measure it first "
                "(infrastructure/scripts/measure_capacity.py) instead of guessing.")
        return ControllerConfig(
            service=self.service_name,
            policy=PolicyConfig(
                capacity_per_instance_rps=self.capacity_per_instance_rps,
                max_instances=self.max_instances,
            ),
            guards=GuardConfig(),
            shape=InstanceShape(vcpu=self.vcpu, memory_gib=self.memory_gib),
            budget=CostBudget(budget_usd=self.budget_usd, planned_hours=self.planned_hours),
            dry_run=self.dry_run,
        )

    def initial_service_config(self) -> ServiceConfig:
        return ServiceConfig(
            min_instances=self.initial_min_instances,
            max_instances=self.max_instances,
            max_concurrency=self.max_concurrency,
        )
