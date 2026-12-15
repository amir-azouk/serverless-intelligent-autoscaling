import numpy as np
import pytest
import torch
from torch import nn

from ml.models import CNN1DForecaster, LSTMForecaster, MLPForecaster
from ml.training import TrainingConfig, train_model


def sample_data():
    x = np.arange(
        20 * 12, dtype=np.float32
    ).reshape(20, 12, 1) / 100

    y = np.linspace(1, 3, 20, dtype=np.float32)

    return x[:12], y[:12], x[12:], y[12:]


@pytest.mark.parametrize(
    "model_class",
    [MLPForecaster, LSTMForecaster, CNN1DForecaster],
)
def test_each_model_trains(model_class):
    result = train_model(
        model_class,
        *sample_data(),
        TrainingConfig(epochs=2, batch_size=4),
    )

    assert len(result.history) == 2
    assert 1 <= result.best_epoch <= 2
    assert not result.model.training

    x = torch.ones(2, 12, 1)

    with torch.inference_mode():
        assert result.model(x).shape == (2, 1)


def test_training_is_repeatable_and_restores_best_epoch():
    config = TrainingConfig(
        epochs=4,
        batch_size=4,
        seed=17,
    )

    first = train_model(MLPForecaster, *sample_data(), config)
    second = train_model(MLPForecaster, *sample_data(), config)

    assert first.history == second.history

    assert first.best_epoch == min(
        first.history,
        key=lambda row: row.validation_mse,
    ).epoch

    for key, value in first.model.state_dict().items():
        assert torch.equal(
            value,
            second.model.state_dict()[key],
        )

    _, _, val_x, val_y = sample_data()

    with torch.inference_mode():
        predictions = first.model(
            torch.from_numpy(val_x)
        ).squeeze(1)

        mse = nn.functional.mse_loss(
            predictions,
            torch.from_numpy(val_y),
        )

    assert mse.item() == pytest.approx(
        first.history[first.best_epoch - 1].validation_mse,
        rel=1e-5,
    )


def test_early_stopping_on_plateau():
    class ZeroModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = nn.Parameter(torch.zeros(1))

        def forward(self, inputs):
            return self.value.expand(len(inputs), 1)

    x = np.zeros((4, 12, 1), dtype=np.float32)
    y = np.zeros(4, dtype=np.float32)

    result = train_model(
        ZeroModel,
        x,
        y,
        x,
        y,
        TrainingConfig(epochs=10, patience=2),
    )

    assert result.best_epoch == 1
    assert len(result.history) == 3


def test_invalid_data_is_rejected():
    train_x, train_y, val_x, val_y = sample_data()

    with pytest.raises(ValueError, match="targets must have shape"):
        train_model(
            MLPForecaster,
            train_x,
            train_y[:-1],
            val_x,
            val_y,
        )

    with pytest.raises(ValueError, match="finite"):
        train_model(
            MLPForecaster,
            train_x,
            train_y,
            val_x,
            np.full_like(val_y, np.nan),
        )