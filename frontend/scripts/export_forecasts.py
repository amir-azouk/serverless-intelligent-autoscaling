"""Export the trained models' predictions for the experiments in their test split."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ml.api import Predictor
from ml.consensus import combine_predictions
from ml.evaluation import evaluate_forecasts
from ml.preprocessing import load_workload_csv, make_windows
from ml.train import predict


def export_forecasts(csv_path, model_dir):
    report = json.loads((model_dir / "report.json").read_text())
    predictor = Predictor(model_dir)
    groups = defaultdict(list)
    for row in load_workload_csv(csv_path):
        if abs(row.interval_seconds - 5) <= 0.5:
            groups[row.experiment_id].append(row)

    experiments = []
    all_actual = []
    all_predictions = defaultdict(list)
    for assignment in report["experiment_assignments"]["test"]:
        experiment_id = assignment["experiment_id"]
        rows = sorted(groups[experiment_id], key=lambda row: row.timestamp)
        if len(rows) != assignment["usable_rows"] or any(
            row.scenario != assignment["scenario"] for row in rows
        ):
            raise ValueError(f"Dataset differs from the saved split for {experiment_id}")
        inputs, actual = make_windows(rows)
        forecasts = {name: predict(model, inputs) for name, model in predictor.models.items()}
        forecasts["consensus"] = combine_predictions(forecasts, predictor.weights)
        all_actual.extend(actual)
        for name, values in forecasts.items():
            all_predictions[name].extend(values)
        experiments.append({
            "id": experiment_id,
            "scenario": assignment["scenario"],
            "metrics": {name: asdict(evaluate_forecasts(actual, values))
                        for name, values in forecasts.items()},
            "points": [
                {"window": i + 1, "observed": float(inputs[i, -1, 0]), "actual": float(target),
                 **{name: float(values[i]) for name, values in forecasts.items()}}
                for i, target in enumerate(actual)
            ],
        })

    for name, values in all_predictions.items():
        measured = asdict(evaluate_forecasts(all_actual, values))
        for key, value in measured.items():
            expected = report["test_metrics"][name][key]
            if value is None and expected is None:
                continue
            np.testing.assert_allclose(value, expected, rtol=1e-5, atol=1e-6)
    return {"model_version": predictor.version, "experiments": experiments}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("ml/data/raw/workload_metrics_v4.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("ml/artifacts/run-002"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = export_forecasts(args.csv, args.model_dir)
    path = Path(__file__).resolve().parents[1] / "public" / f"forecasts-{args.model_dir.name}.json"
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"Verified and exported {len(data['experiments'])} held-out experiments to {path}")
