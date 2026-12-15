"""Data formats used by the autoscaling controller.

- PredictionInput: forecast from Endri's prediction API.
- MetricsSnapshot: metrics from Amir's monitoring or Cloud Run.
- ScalingDecision: the controller's output, shown on the dashboard.

Unknown or misspelt fields are rejected so mistakes show up in tests.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


class _Strict(BaseModel):
    # Reject unknown fields and make objects read-only.
    model_config = ConfigDict(extra="forbid", frozen=True)


def _require_utc(value: datetime) -> datetime:
    """Timestamps must be in UTC, e.g. 2026-12-09T14:00:00Z."""
    if value.tzinfo is None or value.utcoffset().total_seconds() != 0:
        raise ValueError("timestamp must be UTC with an explicit offset, e.g. 2026-12-09T14:00:00Z")
    return value


# --- 1. Prediction from Endri's API -----------------------------------------

class PredictionInput(_Strict):
    """Forecast of the average requests per second over the next horizon (usually 60 s)."""

    schema_version: str = SCHEMA_VERSION
    timestamp: datetime = Field(description="When the forecast was made (UTC).")
    prediction_horizon_seconds: int = Field(gt=0, le=3600)
    unit: str = Field(default="requests_per_second", pattern="^requests_per_second$")
    service: Optional[str] = Field(default=None, description="Cloud Run service name.")
    mlp_prediction: float = Field(ge=0)
    lstm_prediction: float = Field(ge=0)
    cnn_prediction: float = Field(ge=0)
    consensus_prediction: float = Field(ge=0)
    model_version: Optional[str] = Field(
        default=None, max_length=100,
        description="Which model made this, e.g. 'consensus-v1' or 'mock-oracle'.")
    expert_weights: Optional[dict[str, float]] = Field(
        default=None, description="Weight of each model, e.g. {'mlp':0.3,'lstm':0.4,'cnn':0.3}.")

    _utc = field_validator("timestamp")(_require_utc)

    @property
    def expert_spread(self) -> float:
        """How much the three models disagree (highest minus lowest).
        A bigger spread means we add a bigger safety margin."""
        values = (self.mlp_prediction, self.lstm_prediction, self.cnn_prediction)
        return max(values) - min(values)


# --- 2. Metrics from Amir's monitoring or Cloud Run -------------------------

class MetricsSource(str, Enum):
    CLOUD_MONITORING = "cloud_monitoring"      # real Cloud Run metrics
    SIMULATED_WORKLOAD = "simulated_workload"  # Amir's load generator


class MetricsSnapshot(_Strict):
    """One row of metrics (matches Amir's 17-field CSV row)."""

    schema_version: str = SCHEMA_VERSION
    source: MetricsSource
    service: Optional[str] = None
    experiment_id: Optional[str] = Field(default=None, max_length=100, description="Experiment run ID.")
    scenario: Optional[str] = Field(default=None, max_length=50, description="e.g. spike, bursty.")
    timestamp: datetime = Field(description="End of the time window (UTC).")
    interval_seconds: float = Field(gt=0, le=3600, description="Window length, e.g. 5.01.")

    request_count: Optional[int] = Field(default=None, ge=0, description="Requests in the window.")
    request_rate: Optional[float] = Field(
        ge=0, description="Requests per second. Must be sent, but can be null; null rows are not used for decisions.")
    observed_request_span_seconds: Optional[float] = Field(
        default=None, ge=0, description="Time between first and last request.")
    observed_request_rate: Optional[float] = Field(
        default=None, ge=0, description="request_count / span; null if span is 0.")
    first_request_at: Optional[datetime] = None
    last_request_at: Optional[datetime] = None
    avg_latency_ms: Optional[float] = Field(default=None, ge=0)
    p95_latency_ms: Optional[float] = Field(default=None, ge=0)
    error_rate: Optional[float] = Field(default=None, ge=0, le=1, description="Share of failed requests (0-1).")
    cpu_utilisation: Optional[float] = Field(default=None, ge=0, le=1, description="Fraction 0-1.")
    memory_utilisation: Optional[float] = Field(default=None, ge=0, le=1, description="Fraction 0-1.")
    active_instances: Optional[int] = Field(default=None, ge=0)
    idle_instances: Optional[int] = Field(default=None, ge=0, description="Warm instances not serving (Cloud Run).")

    _utc = field_validator("timestamp")(_require_utc)

    @field_validator("first_request_at", "last_request_at")
    @classmethod
    def _optional_utc(cls, v: Optional[datetime]) -> Optional[datetime]:
        return None if v is None else _require_utc(v)


class PredictionRequest(_Strict):
    """What the controller sends to Endri's API: the last 12 rows, oldest first."""

    schema_version: str = SCHEMA_VERSION
    service: Optional[str] = None
    observations: list[MetricsSnapshot] = Field(min_length=1, max_length=720)

    @model_validator(mode="after")
    def _uniform_and_ordered(self) -> "PredictionRequest":
        # Rows must have the same source, the same window length, and be in time order.
        obs = self.observations
        if len({o.source for o in obs}) != 1:
            raise ValueError("observations must all come from the same source")
        nominal = round(obs[0].interval_seconds)
        if any(abs(o.interval_seconds - nominal) > 0.5 for o in obs):
            raise ValueError("observations must all have the same (nominal) interval_seconds")
        if any(b.timestamp <= a.timestamp for a, b in zip(obs, obs[1:])):
            raise ValueError("observations must be in increasing timestamp order")
        return self


# --- 3. Scaling decision (controller output) --------------------------------

class Strategy(str, Enum):
    PREDICTIVE = "predictive"
    THRESHOLD = "threshold"


class Recommendation(str, Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    HOLD = "hold"


class Guard(str, Enum):
    """Reason a scaling change was blocked."""
    COOLDOWN = "cooldown"
    ANTI_FLAPPING = "anti_flapping"
    COST_CAP = "cost_cap"
    MAX_INSTANCES = "max_instances"
    STALE_INPUT = "stale_input"
    DRY_RUN = "dry_run"


class ApplyStatus(str, Enum):
    NOT_ATTEMPTED = "not_attempted"  # no change, blocked, or dry run
    PENDING = "pending"              # sent to Cloud Run, waiting
    SUCCEEDED = "succeeded"          # Cloud Run confirmed it
    FAILED = "failed"                # Cloud Run returned an error


class ServiceConfig(_Strict):
    """Cloud Run settings the controller can change."""
    min_instances: int = Field(ge=0)
    max_instances: int = Field(ge=1)
    max_concurrency: int = Field(ge=1, le=1000)

    @model_validator(mode="after")
    def _min_le_max(self) -> "ServiceConfig":
        if self.min_instances > self.max_instances:
            raise ValueError("min_instances cannot exceed max_instances")
        return self


class ApplyResult(_Strict):
    """Whether the change was applied to Cloud Run."""
    status: ApplyStatus
    operation_name: Optional[str] = Field(default=None, description="Cloud Run operation ID.")
    confirmed_at: Optional[datetime] = Field(default=None, description="Only set when Cloud Run confirms.")
    error: Optional[str] = None

    @model_validator(mode="after")
    def _confirmation_rules(self) -> "ApplyResult":
        if self.status == ApplyStatus.SUCCEEDED and self.confirmed_at is None:
            raise ValueError("a succeeded apply must carry confirmed_at from the API")
        if self.status != ApplyStatus.SUCCEEDED and self.confirmed_at is not None:
            raise ValueError("confirmed_at is only allowed when status is succeeded")
        if self.status == ApplyStatus.FAILED and not self.error:
            raise ValueError("a failed apply must carry the error message")
        return self


class ScalingDecision(_Strict):
    """One decision made by the controller."""

    schema_version: str = SCHEMA_VERSION
    timestamp: datetime
    predicted_request_rate: Optional[float] = Field(
        default=None, ge=0, description="Forecast used. Null for the threshold strategy.")
    scaling_recommendation: Recommendation
    reason: str = Field(min_length=1)
    minimum_instances_target: int = Field(ge=0)

    decision_id: str
    strategy: Strategy
    service: str
    experiment_id: Optional[str] = Field(default=None, max_length=100)
    observed_request_rate: Optional[float] = Field(default=None, ge=0)
    metrics_source: Optional[MetricsSource] = None
    required_instances: Optional[float] = Field(
        default=None, ge=0, description="Instances needed before rounding.")
    recommended_min_instances: Optional[int] = Field(
        default=None, ge=0, description="What the policy wanted before the guards.")
    current_config: ServiceConfig
    target_config: ServiceConfig
    blocked_by: list[Guard] = Field(default_factory=list)
    estimated_hourly_cost_usd: Optional[float] = Field(default=None, ge=0)
    apply: ApplyResult

    @model_validator(mode="after")
    def _consistency(self) -> "ScalingDecision":
        if self.minimum_instances_target != self.target_config.min_instances:
            raise ValueError("minimum_instances_target must equal target_config.min_instances")
        if self.strategy == Strategy.PREDICTIVE and self.predicted_request_rate is None:
            raise ValueError("predictive decisions must record predicted_request_rate")
        changed = self.target_config != self.current_config
        if not changed and self.apply.status != ApplyStatus.NOT_ATTEMPTED:
            raise ValueError("nothing to apply when target_config equals current_config")
        return self
