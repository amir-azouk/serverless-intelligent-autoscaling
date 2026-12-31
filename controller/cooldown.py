"""Cooldown and anti-flapping guards.

- Cooldown: wait a while after a change before making another one.
- Anti-flapping: when scaling down, use the highest target from the last few
  minutes, so a short dip in traffic doesn't remove instances too early.

Scaling up never waits by default, because scaling up late hurts users while
scaling down late only costs a little idle time. This matches the Kubernetes
HPA defaults (scale-up window 0 s, scale-down window 300 s).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Deque, Optional, Tuple


@dataclass(frozen=True)
class GuardConfig:
    # Scaling up is not delayed. A 60 s wait here blocked a whole spike in the
    # 31 Dec end-to-end test, so scale-up is only limited by max instances and cost.
    scale_up_cooldown_s: int = 0

    # Wait 300 s after a change before scaling down (Kubernetes default).
    scale_down_cooldown_s: int = 300

    # How far back to look for the highest target when scaling down.
    scale_down_stabilisation_s: int = 300

    # Ignore predictions older than 15 s (three 5 s updates).
    max_prediction_age_s: int = 15

    def __post_init__(self) -> None:
        for name in ("scale_up_cooldown_s", "scale_down_cooldown_s",
                     "scale_down_stabilisation_s", "max_prediction_age_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass
class GuardState:
    """What the controller remembers between decisions."""

    last_change_at: Optional[datetime] = None
    last_direction: Optional[str] = None          # "up" or "down"
    recent_targets: Deque[Tuple[datetime, int]] = field(default_factory=deque)
    direction_reversals: int = 0                  # how often we switched direction
    changes_applied: int = 0                      # how many changes we made

    def remember_recommendation(self, now: datetime, target: int, window_s: int) -> None:
        self.recent_targets.append((now, target))
        cutoff = now - timedelta(seconds=window_s)
        while self.recent_targets and self.recent_targets[0][0] < cutoff:
            self.recent_targets.popleft()

    def stabilised_target(self) -> int:
        """Highest recent target."""
        return max(t for _, t in self.recent_targets)

    def record_change(self, now: datetime, direction: str) -> None:
        """Call this only after a change is made (or simulated in dry run)."""
        if self.last_direction is not None and direction != self.last_direction:
            self.direction_reversals += 1
        self.last_change_at = now
        self.last_direction = direction
        self.changes_applied += 1

    def cooldown_remaining_s(self, now: datetime, direction: str, cfg: GuardConfig) -> float:
        if self.last_change_at is None:
            return 0.0
        wait = cfg.scale_up_cooldown_s if direction == "up" else cfg.scale_down_cooldown_s
        elapsed = (now - self.last_change_at).total_seconds()
        return max(0.0, wait - elapsed)
