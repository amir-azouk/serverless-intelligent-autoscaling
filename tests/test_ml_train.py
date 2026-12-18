import csv
from datetime import datetime, timedelta, timezone
import json

import pytest
import torch

from ml.models import MLPForecaster
from ml.train import _prepare_splits, prepare_splits, run_training
from ml.training import TrainingConfig


SCENARIOS = (
    "constant",
    "spike",
    "gradual_growth",
    "bursty",
    "sudden_drop",
)

CSV_FIELDS = [
    "timestamp",
    "interval_seconds",
    "source",
    "experiment_id",
    "scenario",
    "request_count",
    "request_rate",
]


def write_v4_csv(path, runs_per_scenario=3, rows_per_experiment=24):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    runs = [
        (scenario, f"{scenario}-run-{run}", run)
        for scenario in SCENARIOS
        for run in range(runs_per_scenario)
    ]

    # Interleave runs at identical timestamps, as the v4 collector can.
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for index in range(rows_per_experiment):
            for scenario, experiment_id, run in runs:
                timestamp = start + timedelta(seconds=5 * index)
                writer.writerow(
                    {
                        "timestamp": timestamp.isoformat(),
                        "interval_seconds": 5.0,
                        "source": "simulated_workload",
                        "experiment_id": experiment_id,
                        "scenario": scenario,
                        "request_count": index,
                        "request_rate": float(1 + run + index % 12),
                    }
                )


def add_short_experiment(path, rows=13):
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)

        for index in range(rows):
            timestamp = start + timedelta(seconds=5 * index)
            writer.writerow(
                {
                    "timestamp": timestamp.isoformat(),
                    "interval_seconds": 5.0,
                    "source": "simulated_workload",
                    "experiment_id": "constant-short-run",
                    "scenario": "constant",
                    "request_count": index,
                    "request_rate": 5.0,
                }
            )


def set_one_bad_interval(path, experiment_id):
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames

    changed = False
    for row in rows:
        if row["experiment_id"] == experiment_id:
            row["interval_seconds"] = "3.43"
            changed = True
            break

    assert changed, f"Experiment {experiment_id} was not found in the test CSV"

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_v4_splits_keep_whole_experiments_held_out(tmp_path):
    path = tmp_path / "workload_metrics_v4.csv"
    write_v4_csv(path, runs_per_scenario=5)

    splits, assignments = _prepare_splits(path)

    train_ids = {item["experiment_id"] for item in assignments["train"]}
    validation_ids = {
        item["experiment_id"] for item in assignments["validation"]
    }
    test_ids = {item["experiment_id"] for item in assignments["test"]}

    assert train_ids.isdisjoint(validation_ids | test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert len(train_ids) == 15
    assert len(validation_ids) == 5
    assert len(test_ids) == 5
    assert all(data[0].shape[1:] == (12, 1) for data in splits.values())
    assert [len(splits[name][0]) for name in ("train", "validation", "test")] == [
        15,
        5,
        5,
    ]


def test_all_experiments_shorter_than_one_window_are_rejected(tmp_path):
    path = tmp_path / "short.csv"
    write_v4_csv(path, runs_per_scenario=3, rows_per_experiment=23)

    with pytest.raises(ValueError, match="complete contiguous forecast window"):
        prepare_splits(path)


def test_small_constant_only_dataset_is_rejected(tmp_path):
    path = tmp_path / "small.csv"
    write_v4_csv(path, runs_per_scenario=1, rows_per_experiment=24)

    with pytest.raises(ValueError, match="at least 3 independent"):
        prepare_splits(path)


def test_short_experiment_and_bad_interval_are_excluded_from_windows(tmp_path):
    path = tmp_path / "workload_metrics_v4.csv"
    write_v4_csv(path, runs_per_scenario=5, rows_per_experiment=30)
    add_short_experiment(path)
    set_one_bad_interval(path, "bursty-run-0")

    splits, assignments = _prepare_splits(path)

    assigned_ids = {
        item["experiment_id"]
        for split_name in ("train", "validation", "test")
        for item in assignments[split_name]
    }

    # The 13-row experiment cannot form a 12-step history plus 12-step target.
    assert "constant-short-run" not in assigned_ids

    # The bad observation is omitted, but the rest of this 30-row experiment
    # still provides complete windows.
    assert "bursty-run-0" in assigned_ids
    assert all(len(inputs) > 0 for inputs, _ in splits.values())

    # Each 30-row experiment produces 7 windows; removing one observation from
    # one experiment reduces the total by one.
    total_windows = sum(len(inputs) for inputs, _ in splits.values())
    assert total_windows == (25 * 7) - 1


def test_runner_saves_checkpoints_and_report(tmp_path):
    path = tmp_path / "workload_metrics_v4.csv"
    output = tmp_path / "run"
    write_v4_csv(path, runs_per_scenario=3)

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = run_training(
            path,
            output,
            TrainingConfig(epochs=1, batch_size=8),
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert set(report["test_metrics"]) == {"mlp", "lstm", "cnn", "consensus"}
    assert sum(report["expert_weights"].values()) == pytest.approx(1.0)
    assert len(report["experiment_assignments"]["test"]) == 5
    assert json.loads((output / "report.json").read_text()) == report

    for name in ("mlp", "lstm", "cnn"):
        assert (output / f"{name}.pt").is_file()

    model = MLPForecaster()
    model.load_state_dict(
        torch.load(
            output / "mlp.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    with pytest.raises(FileExistsError):
        run_training(
            path,
            output,
            TrainingConfig(epochs=1, batch_size=8),
        )