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
    split_by_experiment,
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
    fields = [
        "timestamp", "interval_seconds", "source", "experiment_id",
        "scenario", "request_rate",
    ]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "timestamp": start.isoformat(),
            "interval_seconds": "5.02",
            "source": "simulated_workload",
            "experiment_id": "exp-a",
            "scenario": "spike",
            "request_rate": "3.0",
        })
        writer.writerow({
            "timestamp": (start + timedelta(seconds=5)).isoformat(),
            "interval_seconds": "60",
            "source": "cloud_monitoring",
            "experiment_id": "cloud-exp",
            "scenario": "constant",
            "request_rate": "99.0",
        })
        writer.writerow({
            "timestamp": (start + timedelta(seconds=10)).isoformat(),
            "interval_seconds": "4.98",
            "source": "simulated_workload",
            "experiment_id": "exp-a",
            "scenario": "spike",
            "request_rate": "4.0",
        })

    observations = load_workload_csv(path)

    assert len(observations) == 2
    assert observations[0].request_rate == 3.0
    assert observations[1].request_rate == 4.0
    assert observations[0].experiment_id == "exp-a"
    assert observations[0].scenario == "spike"


def test_loader_sorts_interleaved_experiments_and_skips_null_rates(tmp_path):
    path = tmp_path / "v4.csv"
    fields = [
        "timestamp", "interval_seconds", "source", "experiment_id",
        "scenario", "request_rate",
    ]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(3):
            for experiment_id, scenario, rate in (
                ("exp-a", "spike", str(index + 1)),
                ("exp-b", "bursty", "" if index == 1 else str(index + 4)),
            ):
                writer.writerow({
                    "timestamp": (start + timedelta(seconds=5 * index)).isoformat(),
                    "interval_seconds": "5",
                    "source": "simulated_workload",
                    "experiment_id": experiment_id,
                    "scenario": scenario,
                    "request_rate": rate,
                })

    observations = load_workload_csv(path)
    assert [row.experiment_id for row in observations] == [
        "exp-a", "exp-a", "exp-a", "exp-b", "exp-b",
    ]
    assert [row.request_rate for row in observations] == [1, 2, 3, 4, 6]


def test_windows_never_cross_experiment_boundary():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    observations = [
        MetricObservation(
            timestamp=start + timedelta(seconds=5 * index),
            interval_seconds=5,
            request_rate=float(index),
            experiment_id="exp-a" if index < 24 else "exp-b",
            scenario="constant",
        )
        for index in range(48)
    ]

    inputs, targets = make_windows(observations)
    assert inputs.shape == (2, 12, 1)
    np.testing.assert_array_equal(inputs[:, 0, 0], [0, 24])
    np.testing.assert_array_equal(targets, [17.5, 41.5])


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


def test_experiment_split_keeps_runs_separate_and_scenario_balanced():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    observations = []
    for scenario in ("constant", "spike", "gradual_growth", "bursty", "sudden_drop"):
        for run in range(5):
            observations.extend(
                MetricObservation(
                    timestamp=start + timedelta(seconds=5 * index),
                    interval_seconds=5,
                    request_rate=float(index),
                    experiment_id=f"{scenario}-{run}",
                    scenario=scenario,
                )
                for index in range(24)
            )

    train, validation, test = split_by_experiment(
        observations,
        required_scenarios=("constant", "spike", "gradual_growth", "bursty", "sudden_drop"),
    )
    train_ids = {rows[0].experiment_id for rows in train}
    validation_ids = {rows[0].experiment_id for rows in validation}
    test_ids = {rows[0].experiment_id for rows in test}
    assert train_ids.isdisjoint(validation_ids | test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert len(train) == 15
    assert len(validation) == 5
    assert len(test) == 5


def test_experiment_split_requires_each_scenario():
    observation = MetricObservation(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        interval_seconds=5,
        request_rate=1,
        experiment_id="only-constant",
        scenario="constant",
    )
    with pytest.raises(ValueError, match="missing scenarios"):
        split_by_experiment(
            [observation],
            required_scenarios=("constant", "spike"),
        )
