import argparse
import csv
from dataclasses import asdict
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.consensus import calculate_weights, combine_predictions
from ml.evaluation import evaluate_forecasts, measure_inference_ms
from ml.models import CNN1DForecaster, LSTMForecaster, MLPForecaster
from ml.preprocessing import (
    WindowConfig,
    chronological_split,
    load_workload_csv,
    make_windows,
)
from ml.training import TrainingConfig, train_model


MODEL_CLASSES = {
    "mlp": MLPForecaster,
    "lstm": LSTMForecaster,
    "cnn": CNN1DForecaster,
}


class WeightedEnsemble(nn.Module):
    def __init__(self, models, weights):
        super().__init__()
        self.models = nn.ModuleDict(models)
        self.weights = weights

    def forward(self, inputs):
        return sum(
            self.weights[name] * model(inputs)
            for name, model in self.models.items()
        )


def prepare_splits(csv_path):
    """Split observations and keep windows within each experiment."""
    rows = load_workload_csv(csv_path)

    with Path(csv_path).open(
        newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        if "experiment_id" not in (reader.fieldnames or []):
            raise ValueError("CSV must include experiment_id")

        ids = [
            (row.get("experiment_id") or "").strip()
            for row in reader
            if row.get("source") == "simulated_workload"
        ]

    if len(ids) != len(rows) or any(not value for value in ids):
        raise ValueError(
            "Each simulated row must have an experiment_id"
        )

    if any(abs(row.interval_seconds - 5.0) > 1.0 for row in rows):
        raise ValueError(
            "Use simulated data sampled at approximately 5 seconds"
        )

    experiment_by_time = {
        row.timestamp: eid
        for row, eid in zip(rows, ids)
    }

    raw_splits = chronological_split(rows)
    splits = {}

    for name, raw in zip(
        ("train", "validation", "test"), raw_splits
    ):
        xs, ys = [], []

        for _, group in groupby(
            raw,
            key=lambda row: experiment_by_time[row.timestamp],
        ):
            x, y = make_windows(list(group))

            if len(x):
                xs.append(x)
                ys.append(y)

        if not xs:
            raise ValueError(
                f"No complete windows in {name}. Collect more "
                "5-second samples within each experiment."
            )

        splits[name] = (
            np.concatenate(xs),
            np.concatenate(ys),
        )

    return splits


def predict(model, inputs):
    model.eval()

    with torch.inference_mode():
        return (
            model(torch.from_numpy(inputs))
            .squeeze(1)
            .numpy()
        )


def run_training(
    csv_path,
    output_dir,
    config=TrainingConfig(),
):
    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}"
        )

    splits = prepare_splits(csv_path)

    train_x, train_y = splits["train"]
    val_x, val_y = splits["validation"]
    test_x, test_y = splits["test"]

    # Train each expert using training and validation data.
    results = {
        name: train_model(
            cls, train_x, train_y, val_x, val_y, config
        )
        for name, cls in MODEL_CLASSES.items()
    }

    models = {
        name: result.model
        for name, result in results.items()
    }

    # Calculate expert weights using validation data.
    val_predictions = {
        name: predict(model, val_x)
        for name, model in models.items()
    }

    validation = {
        name: evaluate_forecasts(val_y, values)
        for name, values in val_predictions.items()
    }

    weights = calculate_weights({
        name: metric.mae
        for name, metric in validation.items()
    })

    # Evaluate on held-out test data.
    test_predictions = {
        name: predict(model, test_x)
        for name, model in models.items()
    }

    test_predictions["consensus"] = combine_predictions(
        test_predictions, weights
    )

    test_metrics = {
        name: asdict(evaluate_forecasts(test_y, values))
        for name, values in test_predictions.items()
    }

    # Measure CPU inference time for one input window.
    timing_models = {
        **models,
        "consensus": WeightedEnsemble(models, weights),
    }

    timing = {
        name: measure_inference_ms(
            model, torch.from_numpy(val_x[:1])
        )
        for name, model in timing_models.items()
    }

    report = {
        "schema_version": "1.0",
        "source": "simulated_workload",
        "unit": "requests_per_second",
        "prediction_horizon_seconds": 60,
        "window_config": asdict(WindowConfig()),
        "training_config": asdict(config),
        "window_counts": {
            name: len(data[0])
            for name, data in splits.items()
        },
        "expert_weights": weights,
        "validation_metrics": {
            name: asdict(metric)
            for name, metric in validation.items()
        },
        "test_metrics": test_metrics,
        "inference_ms_batch_size_1": timing,
        "best_epochs": {
            name: result.best_epoch
            for name, result in results.items()
        },
        "history": {
            name: [
                asdict(epoch) for epoch in result.history
            ]
            for name, result in results.items()
        },
    }

    # Save model weights and the evaluation report.
    output_dir.mkdir(parents=True, exist_ok=False)

    for name, model in models.items():
        torch.save(
            model.state_dict(),
            output_dir / f"{name}.pt",
        )

    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate workload forecasters"
    )

    parser.add_argument(
        "--csv",
        default="ml/data/raw/workload_metrics_v3.csv",
    )

    parser.add_argument(
        "--output-dir",
        default="ml/artifacts/run-001",
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    try:
        report = run_training(
            args.csv,
            args.output_dir,
            TrainingConfig(
                epochs=args.epochs,
                seed=args.seed,
            ),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved checkpoints and report to {args.output_dir}")

    print(json.dumps(
        report["test_metrics"],
        indent=2,
        allow_nan=False,
    ))


if __name__ == "__main__":
    main()