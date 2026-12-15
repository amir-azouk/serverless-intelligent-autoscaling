from collections.abc import Mapping
import math

import numpy as np


EXPERTS = ("mlp", "lstm", "cnn")


def calculate_weights(
    validation_mae: Mapping[str, float],
) -> dict[str, float]:
    # Calculate expert weights using inverse validation MAE.

    if set(validation_mae) != set(EXPERTS):
        raise ValueError("MAE must contain mlp, lstm and cnn")

    errors = {
        expert: float(validation_mae[expert])
        for expert in EXPERTS
    }

    if any(
        not math.isfinite(error) or error < 0
        for error in errors.values()
    ):
        raise ValueError("Validation errors must be finite and nonnegative")

    zero_error_experts = [
        expert
        for expert in EXPERTS
        if errors[expert] == 0
    ]

    if zero_error_experts:
        return {
            expert: (
                1.0 / len(zero_error_experts)
                if expert in zero_error_experts
                else 0.0
            )
            for expert in EXPERTS
        }

    # Scaling by the smallest error keeps inverse scores bounded.
    smallest_error = min(errors.values())

    scores = {
        expert: smallest_error / errors[expert]
        for expert in EXPERTS
    }

    total_score = sum(scores.values())

    return {
        expert: scores[expert] / total_score
        for expert in EXPERTS
    }


def combine_predictions(
    predictions: Mapping[str, float | np.ndarray],
    weights: Mapping[str, float],
) -> float | np.ndarray:
    #Combine expert forecasts using normalised weights.

    if set(predictions) != set(EXPERTS):
        raise ValueError("Predictions must contain mlp, lstm and cnn")

    if set(weights) != set(EXPERTS):
        raise ValueError("Weights must contain mlp, lstm and cnn")

    clean_weights = {
        expert: float(weights[expert])
        for expert in EXPERTS
    }

    if any(
        not math.isfinite(weight) or weight < 0
        for weight in clean_weights.values()
    ):
        raise ValueError("Weights must be finite and nonnegative")

    if not math.isclose(
        sum(clean_weights.values()),
        1.0,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("Weights must sum to 1")

    values = {
        expert: np.asarray(predictions[expert], dtype=np.float64)
        for expert in EXPERTS
    }

    shape = values["mlp"].shape

    for value in values.values():
        if value.shape != shape:
            raise ValueError("Prediction shapes must match")

        if value.size == 0:
            raise ValueError("Predictions must not be empty")

        if not np.isfinite(value).all() or (value < 0).any():
            raise ValueError(
                "Predictions must be finite and nonnegative"
            )

    consensus = sum(
        clean_weights[expert] * values[expert]
        for expert in EXPERTS
    )

    if consensus.ndim == 0:
        return float(consensus)

    return consensus