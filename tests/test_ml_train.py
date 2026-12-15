import csv
from datetime import datetime, timedelta, timezone
import json

import pytest
import torch

from ml.models import MLPForecaster
from ml.train import prepare_splits, run_training
from ml.training import TrainingConfig


def write_csv(path, count, boundary=None):
    start = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp",
                "interval_seconds",
                "source",
                "experiment_id",
                "request_rate",
            ],
        )

        writer.writeheader()

        for i in range(count):
            writer.writerow({
                "timestamp": (
                    start + timedelta(seconds=5 * i)
                ).isoformat(),
                "interval_seconds": 5,
                "source": "simulated_workload",
                "experiment_id": (
                    "second"
                    if boundary is not None and i >= boundary
                    else "first"
                ),
                "request_rate": 5 + (i % 20),
            })


def test_windows_do_not_cross_experiments(tmp_path):
    path = tmp_path / "metrics.csv"
    write_csv(path, 240, boundary=80)

    splits = prepare_splits(path)

    assert len(splits["train"][0]) == (
        (80 - 23) + (88 - 23)
    )

    assert len(splits["validation"][0]) == 13
    assert len(splits["test"][0]) == 13


def test_short_dataset_is_rejected(tmp_path):
    path = tmp_path / "short.csv"
    write_csv(path, 37)

    with pytest.raises(
        ValueError, match="No complete windows"
    ):
        prepare_splits(path)


def test_runner_saves_checkpoints_and_report(tmp_path):
    path = tmp_path / "metrics.csv"
    output = tmp_path / "run"

    write_csv(path, 180)

    previous_threads = torch.get_num_threads()

    try:
        torch.set_num_threads(1)

        report = run_training(
            path,
            output,
            TrainingConfig(epochs=1),
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert set(report["test_metrics"]) == {
        "mlp", "lstm", "cnn", "consensus"
    }

    assert sum(
        report["expert_weights"].values()
    ) == pytest.approx(1.0)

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
            TrainingConfig(epochs=1),
        )