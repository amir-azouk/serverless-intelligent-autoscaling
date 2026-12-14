"""Cost model for Cloud Run min-instances (request-based billing).

Why only the *floor* matters for the controller:
With request-based billing, Cloud Run charges active-time rates while an
instance serves requests, whatever caused it to exist. What our controller adds
is warm instances that may sit idle, billed at the lower idle rate. So the
marginal cost of a decision is roughly:

    min_instances x (vCPU x idle_cpu_rate + GiB x idle_memory_rate) x seconds

Prices are configuration, not constants: they change, and europe-west2 (London)
is a Tier 2 region. Defaults are the list prices on
https://cloud.google.com/run/pricing (checked Dec 2026). Confirm the regional
rate in the pricing calculator before quoting costs in the report.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CloudRunPrices:
    """USD list prices, request-based billing."""
    active_cpu_per_vcpu_s: float = 0.000024
    active_mem_per_gib_s: float = 0.0000025
    idle_cpu_per_vcpu_s: float = 0.0000025
    idle_mem_per_gib_s: float = 0.0000025


@dataclass(frozen=True)
class InstanceShape:
    """Per-instance resources. Must match the deployed service (step 6)."""
    vcpu: float = 1.0
    memory_gib: float = 0.5

    def __post_init__(self) -> None:
        if self.vcpu <= 0 or self.memory_gib <= 0:
            raise ValueError("vcpu and memory_gib must be > 0")


@dataclass(frozen=True)
class CostBudget:
    """Turns a money budget into a per-hour cap on the warm floor.

    Example: $10 budget for 100 planned experiment hours -> $0.10/hour cap,
    about 7 idle 1 vCPU / 0.5 GiB instances. The cap follows from the team's
    budget instead of being an arbitrary instance number.
    """
    budget_usd: float = 10.0
    planned_hours: float = 100.0

    def __post_init__(self) -> None:
        if self.budget_usd <= 0 or self.planned_hours <= 0:
            raise ValueError("budget_usd and planned_hours must be > 0")

    @property
    def max_floor_cost_per_hour_usd(self) -> float:
        return self.budget_usd / self.planned_hours


def idle_cost_per_instance_hour(shape: InstanceShape, prices: CloudRunPrices) -> float:
    per_second = shape.vcpu * prices.idle_cpu_per_vcpu_s + shape.memory_gib * prices.idle_mem_per_gib_s
    return per_second * 3600


def floor_cost_per_hour(min_instances: int, shape: InstanceShape, prices: CloudRunPrices) -> float:
    """Worst-case hourly cost of keeping `min_instances` warm and idle."""
    if min_instances < 0:
        raise ValueError("min_instances cannot be negative")
    return min_instances * idle_cost_per_instance_hour(shape, prices)


def max_affordable_floor(budget: CostBudget, shape: InstanceShape, prices: CloudRunPrices) -> int:
    """Largest min-instances whose idle cost stays within the hourly cap."""
    per_instance = idle_cost_per_instance_hour(shape, prices)
    return int(budget.max_floor_cost_per_hour_usd // per_instance)


def run_cost_usd(
    active_instance_seconds: float,
    idle_instance_seconds: float,
    shape: InstanceShape,
    prices: CloudRunPrices,
) -> float:
    """Cost of an experiment run from measured instance-seconds (step 9 uses
    Cloud Monitoring's billable instance time). Excludes the per-request fee
    and the free tier, which are identical for both strategies on the same trace."""
    if active_instance_seconds < 0 or idle_instance_seconds < 0:
        raise ValueError("instance-seconds cannot be negative")
    active = active_instance_seconds * (
        shape.vcpu * prices.active_cpu_per_vcpu_s + shape.memory_gib * prices.active_mem_per_gib_s)
    idle = idle_instance_seconds * (
        shape.vcpu * prices.idle_cpu_per_vcpu_s + shape.memory_gib * prices.idle_mem_per_gib_s)
    return active + idle
