from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionResponse(BaseModel):
    """Prediction payload returned by Member 2's service."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    timestamp: datetime
    prediction_horizon_seconds: Literal[60] = 60

    mlp_prediction: float = Field(ge=0)
    lstm_prediction: float = Field(ge=0)
    cnn_prediction: float = Field(ge=0)
    consensus_prediction: float = Field(ge=0)

    unit: Literal["requests_per_second"] = "requests_per_second"
    service: str | None = None
    model_version: str | None = None
    expert_weights: dict[str, float] | None = None

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_include_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")
        return value.astimezone(timezone.utc)