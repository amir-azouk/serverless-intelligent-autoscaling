import math

import pytest
import torch
from torch import nn

from ml.evaluation import evaluate_forecasts, measure_inference_ms


def test_metrics_and_zero_target_handling():
    metrics = evaluate_forecasts([0, 2, 4], [[1], [1], [6]])
    assert metrics.mae == pytest.approx(4 / 3)
    assert metrics.rmse == pytest.approx(math.sqrt(2))
    assert metrics.mape_percent == pytest.approx(50)
    assert metrics.sample_count == 3
    assert metrics.mape_sample_count == 2


def test_mape_is_undefined_when_all_targets_are_zero():
    metrics = evaluate_forecasts([0, 0], [0, 1])
    assert metrics.mape_percent is None
    assert metrics.mape_sample_count == 0


@pytest.mark.parametrize("actual,predicted", [
    ([], []),
    ([1, 2], [1]),
    ([float("nan")], [1]),
    ([1], [float("inf")]),
    ([[1, 2]], [[1, 2]]),
])
def test_invalid_forecasts_are_rejected(actual, predicted):
    with pytest.raises(ValueError):
        evaluate_forecasts(actual, predicted)


def test_timing_restores_training_mode():
    model = nn.Sequential(nn.Flatten(), nn.Linear(1, 1))
    model.train()
    elapsed = measure_inference_ms(model, torch.ones(2, 1, 1), warmup=1, repeats=2)
    assert elapsed >= 0
    assert model.training


def test_timing_rejects_empty_batches():
    with pytest.raises(ValueError):
        measure_inference_ms(nn.Identity(), torch.empty(0, 12, 1))
