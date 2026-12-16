import argparse
from dataclasses import asdict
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
    load_workload_csv,
    make_windows,
    split_by_experiment,
)
from ml.training import TrainingConfig, train_model
from workload.scenarios import SUPPORTED_SCENARIOS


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


def _prepare_splits(csv_path):
    """Prepare v4 splits, keeping independent experiments intact."""
    rows = load_workload_csv(csv_path)
    if not rows:
        raise ValueError("No usable simulated_workload rows in the v4 CSV")
    if any(abs(row.interval_seconds - 5.0) > 0.5 for row in rows):
        raise ValueError(
            "v4 model data must use intervals within 0.5 seconds of 5 seconds"
        )

    raw_splits = split_by_experiment(
        rows,
        required_scenarios=SUPPORTED_SCENARIOS,
    )
    splits = {}
    assignments = {}

    for name, raw in zip(
        ("train", "validation", "test"), raw_splits
    ):
        xs, ys = [], []
        assignments[name] = []

        for experiment in raw:
            x, y = make_windows(experiment)
            experiment_id = experiment[0].experiment_id
            scenario = experiment[0].scenario
            if not len(x):
                raise ValueError(
                    f"Experiment {experiment_id} ({scenario}) in {name} has "
                    f"only {len(experiment)} usable rows. At least "
                    f"{WindowConfig().history_steps + WindowConfig().horizon_steps} "
                    "contiguous rows are required for one forecast window."
                )
            xs.append(x)
            ys.append(y)
            assignments[name].append({
                "experiment_id": experiment_id,
                "scenario": scenario,
                "usable_rows": len(experiment),
            })

        if not xs:
            raise ValueError(
                f"No experiments assigned to {name}"
            )

        splits[name] = (
            np.concatenate(xs),
            np.concatenate(ys),
        )

    return splits, assignments


def prepare_splits(csv_path):
    """Return train, validation and test windows from canonical v4 data."""
    splits, _ = _prepare_splits(csv_path)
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

    splits, experiment_assignments = _prepare_splits(csv_path)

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
        "experiment_assignments": experiment_assignments,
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
        default="ml/data/raw/workload_metrics_v4.csv",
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
