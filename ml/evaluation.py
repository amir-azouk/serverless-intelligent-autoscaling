from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class ForecastMetrics:
    mae: float
    rmse: float
    mape_percent: float | None
    sample_count: int
    mape_sample_count: int


def _as_vector(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or array.size == 0:
        raise ValueError("values must have shape (N,) or (N, 1), with N > 0")
    if not np.isfinite(array).all():
        raise ValueError("values must be finite")
    return array


def evaluate_forecasts(actual, predicted) -> ForecastMetrics:
    # Calculates errors in requests per second. MAPE excludes zero targets.
    actual = _as_vector(actual)
    predicted = _as_vector(predicted)
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same length")

    errors = predicted - actual
    nonzero = actual != 0
    mape = (
        float(np.mean(np.abs(errors[nonzero] / actual[nonzero])) * 100)
        if nonzero.any()
        else None
    )
    return ForecastMetrics(
        mae=float(np.mean(np.abs(errors))),
        rmse=float(np.sqrt(np.mean(errors ** 2))),
        mape_percent=mape,
        sample_count=int(actual.size),
        mape_sample_count=int(nonzero.sum()),
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_inference_ms(
    model: nn.Module,
    inputs: torch.Tensor,
    warmup: int = 5,
    repeats: int = 30,
) -> float:
    # Return mean milliseconds per pass for the batch provided.
    if not isinstance(inputs, torch.Tensor) or inputs.ndim != 3 or inputs.shape[0] == 0:
        raise ValueError("inputs must be a nonempty 3D tensor")
    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be nonnegative and repeats must be positive")

    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            for _ in range(warmup):
                model(inputs)
            _synchronize(inputs.device)
            start = perf_counter()
            for _ in range(repeats):
                model(inputs)
            _synchronize(inputs.device)
            elapsed = perf_counter() - start
    finally:
        model.train(was_training)

    return elapsed * 1000 / repeats
