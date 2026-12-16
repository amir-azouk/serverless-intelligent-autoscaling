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


def write_v4_csv(path, runs_per_scenario=3, rows_per_experiment=24):
    fields = [
        "timestamp",
        "interval_seconds",
        "source",
        "experiment_id",
        "scenario",
        "request_count",
        "request_rate",
    ]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    runs = [
        (scenario, f"{scenario}-run-{run}", run)
        for scenario in SCENARIOS
        for run in range(runs_per_scenario)
    ]

    # Interleave runs at identical timestamps as the v4 collector can.
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(rows_per_experiment):
            for scenario, experiment_id, run in runs:
                timestamp = start + timedelta(seconds=5 * index)
                writer.writerow({
                    "timestamp": timestamp.isoformat(),
                    "interval_seconds": 5.0,
                    "source": "simulated_workload",
                    "experiment_id": experiment_id,
                    "scenario": scenario,
                    "request_count": index,
                    "request_rate": float(1 + run + index % 12),
                })


def test_v4_splits_keep_whole_experiments_held_out(tmp_path):
    path = tmp_path / "workload_metrics_v4.csv"
    write_v4_csv(path, runs_per_scenario=5)

    splits, assignments = _prepare_splits(path)

    train_ids = {
        item["experiment_id"]
        for item in assignments["train"]
    }
    validation_ids = {
        item["experiment_id"]
        for item in assignments["validation"]
    }
    test_ids = {
        item["experiment_id"]
        for item in assignments["test"]
    }

    assert train_ids.isdisjoint(validation_ids | test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert len(train_ids) == 15
    assert len(validation_ids) == 5
    assert len(test_ids) == 5
    assert all(data[0].shape[1:] == (12, 1) for data in splits.values())
    assert [len(splits[name][0]) for name in ("train", "validation", "test")] == [
        15, 5, 5
    ]


def test_v4_runner_rejects_short_experiments(tmp_path):
    path = tmp_path / "short.csv"
    write_v4_csv(path, runs_per_scenario=3, rows_per_experiment=23)
    with pytest.raises(ValueError, match="At least 24 contiguous rows"):
        prepare_splits(path)


def test_current_small_constant_only_v4_sample_is_rejected(tmp_path):
    path = tmp_path / "small.csv"
    write_v4_csv(path, runs_per_scenario=1, rows_per_experiment=23)
    with pytest.raises(ValueError, match="at least 3 independent"):
        prepare_splits(path)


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

    assert set(report["test_metrics"]) == {
        "mlp", "lstm", "cnn", "consensus"
    }
    assert sum(report["expert_weights"].values()) == pytest.approx(1.0)
    assert len(report["experiment_assignments"]["test"]) == 5
    assert json.loads(
        (output / "report.json").read_text()
    ) == report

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
