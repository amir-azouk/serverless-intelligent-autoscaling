"""Cloud Run cost estimates for keeping instances warm.

The controller only adds idle (warm) instances, so we estimate:
    min_instances x idle price per instance x time

Prices come from https://cloud.google.com/run/pricing (Dec 2026) and can be changed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CloudRunPrices:
    """Cloud Run prices in USD (request-based billing)."""
    active_cpu_per_vcpu_s: float = 0.000024
    active_mem_per_gib_s: float = 0.0000025
    idle_cpu_per_vcpu_s: float = 0.0000025
    idle_mem_per_gib_s: float = 0.0000025


@dataclass(frozen=True)
class InstanceShape:
    """CPU and memory per instance. Must match the deployed service."""
    vcpu: float = 1.0
    memory_gib: float = 0.5

    def __post_init__(self) -> None:
        if self.vcpu <= 0 or self.memory_gib <= 0:
            raise ValueError("vcpu and memory_gib must be > 0")


@dataclass(frozen=True)
class CostBudget:
    """Turns the budget into a max cost per hour.
    Example: $10 over 100 hours = $0.10/hour, about 7 idle instances."""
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
    """Hourly cost of keeping min_instances warm and idle."""
    if min_instances < 0:
        raise ValueError("min_instances cannot be negative")
    return min_instances * idle_cost_per_instance_hour(shape, prices)


def max_affordable_floor(budget: CostBudget, shape: InstanceShape, prices: CloudRunPrices) -> int:
    """Most instances we can keep warm within the hourly budget."""
    per_instance = idle_cost_per_instance_hour(shape, prices)
    return int(budget.max_floor_cost_per_hour_usd // per_instance)


def run_cost_usd(
    active_instance_seconds: float,
    idle_instance_seconds: float,
    shape: InstanceShape,
    prices: CloudRunPrices,
) -> float:
    """Cost of an experiment from active and idle instance-seconds.
    Leaves out request fees and the free tier (same for both strategies)."""
    if active_instance_seconds < 0 or idle_instance_seconds < 0:
        raise ValueError("instance-seconds cannot be negative")
    active = active_instance_seconds * (
        shape.vcpu * prices.active_cpu_per_vcpu_s + shape.memory_gib * prices.active_mem_per_gib_s)
    idle = idle_instance_seconds * (
        shape.vcpu * prices.idle_cpu_per_vcpu_s + shape.memory_gib * prices.idle_mem_per_gib_s)
    return active + idle
