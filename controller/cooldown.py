"""Cooldown and anti-flapping guards.

Two separate problems:

* Cooldown: after a configuration change, wait before the next one. Cloud Run
  needs time to start instances, and Cloud Monitoring reports at 60 s
  resolution. Deciding again sooner would react to data that does not yet show
  the previous change.

* Flapping: noisy load (e.g. Amir's "bursty" scenario alternates every 5 s)
  makes the target bounce up and down. Each bounce is an Admin API call and
  either a cold start or wasted idle cost. We use the Kubernetes HPA approach:
  a scale-down may only go to the *highest* target recommended during the last
  `scale_down_stabilisation_s` seconds, so a brief dip cannot pull capacity
  away just before load returns.

Both are asymmetric on purpose. Scaling up late costs latency and cold starts.
Scaling down late costs a few minutes of idle instances at the idle rate, and
Cloud Run keeps idle instances for up to 15 minutes anyway.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Deque, Optional, Tuple


@dataclass(frozen=True)
class GuardConfig:
    # Minimum time after any change before scaling UP again. 60 s matches the
    # prediction horizon and Cloud Monitoring's 60 s resolution.
    scale_up_cooldown_s: int = 60

    # Minimum time after any change before scaling DOWN. 300 s = the default
    # scale-down stabilisation window of the Kubernetes HPA.
    scale_down_cooldown_s: int = 300

    # Window over which the highest recommendation is kept for scale-down.
    scale_down_stabilisation_s: int = 300

    # A prediction older than this is ignored. 15 s = three of Endri's 5 s
    # publish periods, so one or two late messages are tolerated.
    max_prediction_age_s: int = 15

    def __post_init__(self) -> None:
        for name in ("scale_up_cooldown_s", "scale_down_cooldown_s",
                     "scale_down_stabilisation_s", "max_prediction_age_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass
class GuardState:
    """Memory the controller keeps between decisions."""

    last_change_at: Optional[datetime] = None
    last_direction: Optional[str] = None          # "up" or "down"
    recent_targets: Deque[Tuple[datetime, int]] = field(default_factory=deque)
    direction_reversals: int = 0                  # evaluation metric: how often we flipped
    changes_applied: int = 0                      # evaluation metric: config updates

    def remember_recommendation(self, now: datetime, target: int, window_s: int) -> None:
        self.recent_targets.append((now, target))
        cutoff = now - timedelta(seconds=window_s)
        while self.recent_targets and self.recent_targets[0][0] < cutoff:
            self.recent_targets.popleft()

    def stabilised_target(self) -> int:
        """Highest target recommended inside the stabilisation window."""
        return max(t for _, t in self.recent_targets)

    def record_change(self, now: datetime, direction: str) -> None:
        """Call only when the change is applied (or simulated in dry run)."""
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
