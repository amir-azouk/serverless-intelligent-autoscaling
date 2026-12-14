import csv
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from ml.contracts import PredictionResponse
from ml.preprocessing import (
    MetricObservation,
    WindowConfig,
    chronological_split,
    load_workload_csv,
    make_windows,
)


def make_observations(count: int) -> list[MetricObservation]:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    return [
        MetricObservation(
            timestamp=start + timedelta(seconds=5 * index),
            interval_seconds=5.0,
            request_rate=float(index),
        )
        for index in range(count)
    ]


def test_prediction_contract_accepts_agreed_response():
    result = PredictionResponse(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        mlp_prediction=2.0,
        lstm_prediction=3.0,
        cnn_prediction=4.0,
        consensus_prediction=3.0,
    )

    assert result.prediction_horizon_seconds == 60
    assert result.unit == "requests_per_second"


def test_prediction_contract_rejects_naive_timestamp():
    with pytest.raises(ValidationError):
        PredictionResponse(
            timestamp=datetime(2026, 1, 1),
            mlp_prediction=2.0,
            lstm_prediction=3.0,
            cnn_prediction=4.0,
            consensus_prediction=3.0,
        )


def test_windows_use_past_12_rows_and_mean_of_next_12():
    observations = make_observations(36)

    inputs, targets = make_windows(observations)

    assert inputs.shape == (13, 12, 1)
    np.testing.assert_array_equal(inputs[0, :, 0], np.arange(12))
    assert targets[0] == 17.5  # Mean of rates 12 through 23.


def test_loader_keeps_simulated_rows_and_accepts_interval_variation(tmp_path):
    path = tmp_path / "metrics.csv"
    fields = ["timestamp", "interval_seconds", "source", "request_rate"]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "timestamp": start.isoformat(),
            "interval_seconds": "5.02",
            "source": "simulated_workload",
            "request_rate": "3.0",
        })
        writer.writerow({
            "timestamp": (start + timedelta(seconds=5)).isoformat(),
            "interval_seconds": "60",
            "source": "cloud_monitoring",
            "request_rate": "99.0",
        })
        writer.writerow({
            "timestamp": (start + timedelta(seconds=10)).isoformat(),
            "interval_seconds": "4.98",
            "source": "simulated_workload",
            "request_rate": "4.0",
        })

    observations = load_workload_csv(path)

    assert len(observations) == 2
    assert observations[0].request_rate == 3.0
    assert observations[1].request_rate == 4.0


def test_loader_rejects_old_csv_without_v2_columns(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text(
        "timestamp,request_count,request_rate\n"
        "2026-01-01T00:00:00+00:00,10,2.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing required columns"):
        load_workload_csv(path)


def test_chronological_splits_are_windowed_separately():
    observations = make_observations(240)

    train, validation, test = chronological_split(observations)

    train_x, train_y = make_windows(train)
    validation_x, validation_y = make_windows(validation)
    test_x, test_y = make_windows(test)

    assert train_x[0, 0, 0] == 0
    assert validation_x[0, 0, 0] == 168
    assert test_x[0, 0, 0] == 204

    # Targets stay within the time period used to make each split.
    assert train_y.max() < 168
    assert validation_y.max() < 204
    assert test_y.size > 0


def test_large_time_gap_breaks_windows():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    observations = []

    for index in range(48):
        gap_offset = 120 if index >= 24 else 0
        observations.append(
            MetricObservation(
                timestamp=start + timedelta(
                    seconds=5 * index + gap_offset
                ),
                interval_seconds=5.0,
                request_rate=float(index),
            )
        )

    inputs, targets = make_windows(observations, WindowConfig())

    # Each 24-row segment creates one complete example.
    assert inputs.shape == (2, 12, 1)
    assert targets[0] == 17.5
    assert targets[1] == 41.5