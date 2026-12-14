import csv
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class MetricObservation:
    timestamp: datetime
    interval_seconds: float
    request_rate: float


@dataclass(frozen=True)
class WindowConfig:
    history_steps: int = 12
    horizon_steps: int = 12
    nominal_interval_seconds: float = 5.0
    max_gap_factor: float = 1.5

    def __post_init__(self) -> None:
        if self.history_steps <= 0 or self.horizon_steps <= 0:
            raise ValueError("history_steps and horizon_steps must be positive")
        if (
            not math.isfinite(self.nominal_interval_seconds)
            or self.nominal_interval_seconds <= 0
        ):
            raise ValueError("nominal_interval_seconds must be positive")
        if not math.isfinite(self.max_gap_factor) or self.max_gap_factor <= 0:
            raise ValueError("max_gap_factor must be positive")


def load_workload_csv(
    path: str | Path,
    source: str = "simulated_workload",
) -> list[MetricObservation]:
    """Load v2 CSV observations from one source, oldest first."""

    required_columns = {
        "timestamp",
        "interval_seconds",
        "source",
        "request_rate",
    }
    observations: list[MetricObservation] = []

    with Path(path).open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise ValueError("CSV is missing its header row")

        missing = required_columns - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"CSV is missing required columns: {sorted(missing)}"
            )

        for line_number, row in enumerate(reader, start=2):
            if row.get("source") != source:
                continue

            try:
                timestamp_text = (row.get("timestamp") or "").strip()
                timestamp = datetime.fromisoformat(
                    timestamp_text.replace("Z", "+00:00")
                )
                interval = float(row.get("interval_seconds") or "")
                request_rate = float(row.get("request_rate") or "")

                if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                    raise ValueError("timestamp must include a timezone")
                if not math.isfinite(interval) or interval <= 0:
                    raise ValueError("interval_seconds must be positive")
                if not math.isfinite(request_rate) or request_rate < 0:
                    raise ValueError("request_rate must be non-negative")

                timestamp = timestamp.astimezone(timezone.utc)

            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    f"Invalid CSV row {line_number}: {error}"
                ) from error

            if observations and timestamp <= observations[-1].timestamp:
                raise ValueError(
                    f"CSV timestamps must increase; problem at row {line_number}"
                )

            observations.append(
                MetricObservation(
                    timestamp=timestamp,
                    interval_seconds=interval,
                    request_rate=request_rate,
                )
            )

    return observations


def make_windows(
    observations: Sequence[MetricObservation],
    config: WindowConfig = WindowConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create input windows from 12 past rates and targets from the mean rate
    over the following 12 observations.

    Returns:
        inputs: shape (number_of_windows, history_steps, 1)
        targets: shape (number_of_windows,)
    """

    segments: list[list[MetricObservation]] = []
    current_segment: list[MetricObservation] = []
    maximum_gap = (
        config.nominal_interval_seconds * config.max_gap_factor
    )

    for observation in observations:
        if current_segment:
            gap = (
                observation.timestamp - current_segment[-1].timestamp
            ).total_seconds()

            if gap <= 0:
                raise ValueError("observation timestamps must increase")

            # A missing sample breaks a sequence, so no training window
            # can span across that gap.
            if gap > maximum_gap:
                segments.append(current_segment)
                current_segment = []

        current_segment.append(observation)

    if current_segment:
        segments.append(current_segment)

    inputs: list[list[list[float]]] = []
    targets: list[float] = []

    for segment in segments:
        window_count = (
            len(segment) - config.history_steps - config.horizon_steps + 1
        )

        for start in range(max(0, window_count)):
            history_end = start + config.history_steps
            future_end = history_end + config.horizon_steps

            history = segment[start:history_end]
            future = segment[history_end:future_end]

            inputs.append([[item.request_rate] for item in history])
            targets.append(
                sum(item.request_rate for item in future) / len(future)
            )

    if not inputs:
        return (
            np.empty((0, config.history_steps, 1), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        np.asarray(inputs, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


def chronological_split(
    observations: Sequence[MetricObservation],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> tuple[
    list[MetricObservation],
    list[MetricObservation],
    list[MetricObservation],
]:
    # Split the raw rows in time order, before creating windows

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio plus validation_ratio must be less than 1")

    train_end = int(len(observations) * train_ratio)
    validation_end = train_end + int(
        len(observations) * validation_ratio
    )

    if (
        train_end == 0
        or validation_end <= train_end
        or validation_end >= len(observations)
    ):
        raise ValueError("not enough observations for three splits")

    return (
        list(observations[:train_end]),
        list(observations[train_end:validation_end]),
        list(observations[validation_end:]),
    )