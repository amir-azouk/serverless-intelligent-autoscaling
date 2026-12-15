"""Save the data formats as JSON schema files.

Run: python -m controller.export_schemas
"""
import json
from pathlib import Path

from controller.contracts import MetricsSnapshot, PredictionInput, PredictionRequest, ScalingDecision

OUT = Path(__file__).parent / "schemas"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, model in {
        "prediction_request": PredictionRequest,
        "prediction_input": PredictionInput,
        "metrics_snapshot": MetricsSnapshot,
        "scaling_decision": ScalingDecision,
    }.items():
        path = OUT / f"{name}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2) + "\n")
        print(f"wrote {path}")
