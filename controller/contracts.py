"""Data contracts between the autoscaling controller and the rest of the system.

Three messages cross the controller's boundary:

1. PredictionInput  - produced by Member 2's consensus prediction API.
2. MetricsSnapshot  - observed workload, either real Cloud Run metrics
                      (Cloud Monitoring) or simulated values from Member 1.
3. ScalingDecision  - produced by this controller, consumed by the frontend
                      and written to the evaluation log.

Every message carries `schema_version` so that a teammate can change a format
without silently breaking the controller. Unknown extra fields are rejected so
that typos (e.g. "consensus_predicton") fail loudly in tests instead of being
ignored at demo time.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _require_utc(value: datetime) -> datetime:
    """Agreed 14 Dec: all timestamps are UTC with an explicit offset ("Z" or "+00:00").
    A naive timestamp is ambiguous (local Mac time vs UTC) and is rejected."""
    if value.tzinfo is None or value.utcoffset().total_seconds() != 0:
        raise ValueError("timestamp must be UTC with an explicit offset, e.g. 2026-12-09T14:00:00Z")
    return value


# ---------------------------------------------------------------------------
# 1. Prediction input (Member 2 -> controller)
# ---------------------------------------------------------------------------

class PredictionInput(_Strict):
    """Consensus forecast of request rate for the next horizon.

    Agreed with Endri (Member 2): consensus_prediction is the AVERAGE request
    rate, in requests per second, over the next prediction_horizon_seconds
    (60 s = the mean of the next 12 five-second intervals), not a total count. The four original fields from the brief are unchanged;
    `schema_version`, `unit`, `service` and `expert_weights` are additions that
    are optional so Member 2's current output still validates.
    """

    schema_version: str = SCHEMA_VERSION
    timestamp: datetime = Field(description="When the forecast was made (UTC, ISO 8601).")
    prediction_horizon_seconds: int = Field(gt=0, le=3600)
    unit: str = Field(default="requests_per_second", pattern="^requests_per_second$")
    service: Optional[str] = Field(default=None, description="Cloud Run service the forecast is for.")
    mlp_prediction: float = Field(ge=0)
    lstm_prediction: float = Field(ge=0)
    cnn_prediction: float = Field(ge=0)
    consensus_prediction: float = Field(ge=0)
    model_version: Optional[str] = Field(
        default=None, max_length=100,
        description="Which model produced this, e.g. 'consensus-v1'. The local mock server "
        "sends 'mock-oracle' so mock-driven runs are never mistaken for real ML results.")
    expert_weights: Optional[dict[str, float]] = Field(
        default=None,
        description="Weights used by the consensus mechanism, e.g. {'mlp':0.3,'lstm':0.4,'cnn':0.3}. "
        "Logged so the decision can be traced back to the paper's weighting.",
    )

    _utc = field_validator("timestamp")(_require_utc)

    @property
    def expert_spread(self) -> float:
        """Disagreement between experts (max - min). Used later to add a safety
        margin when the experts disagree, which is the main idea we borrow from
        the multi-expert consensus paper."""
        values = (self.mlp_prediction, self.lstm_prediction, self.cnn_prediction)
        return max(values) - min(values)


# ---------------------------------------------------------------------------
# 2. Metrics snapshot (Cloud Monitoring or Member 1 simulator -> controller)
# ---------------------------------------------------------------------------

class MetricsSource(str, Enum):
    CLOUD_MONITORING = "cloud_monitoring"      # real Cloud Run metrics
    SIMULATED_WORKLOAD = "simulated_workload"  # Member 1's load generator / trace replay


class MetricsSnapshot(_Strict):
    """Observed conditions over one collection interval.

    Field names match the team's shared workload dataset (Member 1, Amir):
    timestamp, request_count, request_rate, avg_latency_ms, p95_latency_ms,
    error_rate, cpu_utilisation, memory_utilisation, active_instances.

    Two additions: `source` (mandatory) so real Cloud Run evidence is never
    confused with simulated or local measurements, and `interval_seconds` so a
    request_count can be turned into a rate. Fields a source cannot measure are
    null rather than invented (e.g. a local run has no Cloud Run instance count).
    """

    schema_version: str = SCHEMA_VERSION
    source: MetricsSource
    service: Optional[str] = None
    experiment_id: Optional[str] = Field(
        default=None, max_length=100, description="Groups rows from one experiment run.")
    scenario: Optional[str] = Field(
        default=None, max_length=50, description="Workload scenario, e.g. spike, bursty.")
    timestamp: datetime = Field(description="End of the collection interval (UTC).")
    interval_seconds: float = Field(
        gt=0, le=3600,
        description="Measured window length. Amir's backend reports the actual elapsed time, e.g. 5.01.")

    request_count: Optional[int] = Field(default=None, ge=0, description="Requests in the interval.")
    request_rate: Optional[float] = Field(
        ge=0,
        description="Requests per second over the interval (or over the experiment's overlap with it). "
        "Required, but may be null: Amir's monitoring.py reports null when an experiment did not "
        "overlap the window. Rows with a null rate are stored but never used for decisions.")
    # Extra fields in Amir's workload_metrics_v4 rows (backend/app/services/monitoring.py).
    # Accepted and kept for evaluation; the controller's decisions use request_rate.
    observed_request_span_seconds: Optional[float] = Field(
        default=None, ge=0, description="Time between first and last request in the window.")
    observed_request_rate: Optional[float] = Field(
        default=None, ge=0, description="request_count / observed span; null if span is 0.")
    first_request_at: Optional[datetime] = None
    last_request_at: Optional[datetime] = None
    avg_latency_ms: Optional[float] = Field(default=None, ge=0)
    p95_latency_ms: Optional[float] = Field(default=None, ge=0)
    error_rate: Optional[float] = Field(default=None, ge=0, le=1, description="Proportion of failed requests.")
    cpu_utilisation: Optional[float] = Field(
        default=None, ge=0, le=1, description="Fraction 0-1 (agreed 14 Dec; psutil percent / 100).")
    memory_utilisation: Optional[float] = Field(
        default=None, ge=0, le=1, description="Fraction 0-1 (agreed 14 Dec; psutil percent / 100).")
    active_instances: Optional[int] = Field(default=None, ge=0)
    idle_instances: Optional[int] = Field(
        default=None, ge=0, description="Cloud Run only: warm instances not serving (cost of min-instances).")

    _utc = field_validator("timestamp")(_require_utc)

    @field_validator("first_request_at", "last_request_at")
    @classmethod
    def _optional_utc(cls, v: Optional[datetime]) -> Optional[datetime]:
        return None if v is None else _require_utc(v)


class PredictionRequest(_Strict):
    """Body of POST /api/v1/predictions (controller -> Endri's prediction API).

    Agreed with Endri: every 5 s the controller sends the latest 12 five-second
    observations (one minute of history), oldest first, and receives a
    PredictionInput. All rows must share one source and one interval: 5 s
    simulated rows and 60 s Cloud Monitoring rows mean different things and
    must never be mixed in one model input.
    """

    schema_version: str = SCHEMA_VERSION
    service: Optional[str] = None
    observations: list[MetricsSnapshot] = Field(min_length=1, max_length=720)

    @model_validator(mode="after")
    def _uniform_and_ordered(self) -> "PredictionRequest":
        obs = self.observations
        if len({o.source for o in obs}) != 1:
            raise ValueError("observations must all come from the same source")
        nominal = round(obs[0].interval_seconds)
        if any(abs(o.interval_seconds - nominal) > 0.5 for o in obs):
            raise ValueError("observations must all have the same (nominal) interval_seconds")
        if any(b.timestamp <= a.timestamp for a, b in zip(obs, obs[1:])):
            raise ValueError("observations must be in increasing timestamp order")
        return self


# ---------------------------------------------------------------------------
# 3. Scaling decision (controller -> frontend + evaluation log)
# ---------------------------------------------------------------------------

class Strategy(str, Enum):
    PREDICTIVE = "predictive"
    THRESHOLD = "threshold"


class Recommendation(str, Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    HOLD = "hold"


class Guard(str, Enum):
    """Why a recommendation was not applied (if it was not)."""
    COOLDOWN = "cooldown"
    ANTI_FLAPPING = "anti_flapping"
    COST_CAP = "cost_cap"
    MAX_INSTANCES = "max_instances"
    STALE_INPUT = "stale_input"
    DRY_RUN = "dry_run"


class ApplyStatus(str, Enum):
    NOT_ATTEMPTED = "not_attempted"  # hold, guarded, or dry run
    PENDING = "pending"              # API call sent, long-running operation not finished
    SUCCEEDED = "succeeded"          # Cloud Run Admin API operation reported done
    FAILED = "failed"                # API returned an error


class ServiceConfig(_Strict):
    """The Cloud Run settings the controller is allowed to change."""
    min_instances: int = Field(ge=0)
    max_instances: int = Field(ge=1)
    max_concurrency: int = Field(ge=1, le=1000)

    @model_validator(mode="after")
    def _min_le_max(self) -> "ServiceConfig":
        if self.min_instances > self.max_instances:
            raise ValueError("min_instances cannot exceed max_instances")
        return self


class ApplyResult(_Strict):
    status: ApplyStatus
    operation_name: Optional[str] = Field(default=None, description="Cloud Run LRO name, for audit.")
    confirmed_at: Optional[datetime] = Field(default=None, description="Set only when the API confirms.")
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
    """One controller decision. The first five fields match the format in the
    brief; the rest make the decision auditable and comparable across strategies."""

    schema_version: str = SCHEMA_VERSION
    timestamp: datetime
    predicted_request_rate: Optional[float] = Field(
        default=None, ge=0, description="Consensus RPS used. Null for the threshold strategy.")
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
        default=None, ge=0, description="Raw capacity estimate before rounding and guards.")
    recommended_min_instances: Optional[int] = Field(
        default=None, ge=0,
        description="What the policy asked for before cooldown / anti-flapping / cost guards. "
        "minimum_instances_target is what remains after the guards.")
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
