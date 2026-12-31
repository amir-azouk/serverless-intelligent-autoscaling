import pytest
import torch

from ml.models import CNN1DForecaster, LSTMForecaster, MLPForecaster


MODEL_CLASSES = [
    MLPForecaster,
    LSTMForecaster,
    CNN1DForecaster,
]


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_forecaster_returns_one_nonnegative_value_per_input(model_class):
    model = model_class()
    inputs = torch.randn(8, 12, 1)

    forecasts = model(inputs)

    assert forecasts.shape == (8, 1)
    assert torch.isfinite(forecasts).all()
    assert (forecasts >= 0).all()


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_forecaster_rejects_wrong_sequence_length(model_class):
    model = model_class()
    inputs = torch.randn(4, 11, 1)

    with pytest.raises(ValueError, match="Expected input shape"):
        model(inputs)


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_forecaster_accepts_multiple_features(model_class):
    model = model_class(input_features=3)
    inputs = torch.randn(5, 12, 3)

    forecasts = model(inputs)

    assert forecasts.shape == (5, 1)