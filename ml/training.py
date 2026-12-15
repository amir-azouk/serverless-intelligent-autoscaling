from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    patience: int = 8
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0 or self.patience <= 0:
            raise ValueError("epochs, batch_size and patience must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    training_mse: float
    validation_mse: float


@dataclass
class TrainingResult:
    model: nn.Module
    history: list[EpochMetrics]
    best_epoch: int


def _dataset(inputs, targets) -> TensorDataset:
    x = torch.as_tensor(np.asarray(inputs), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(targets), dtype=torch.float32)

    if y.ndim == 1:
        y = y.unsqueeze(1)

    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] == 0 or x.shape[2] == 0:
        raise ValueError("inputs must have nonempty shape (N, steps, features)")

    if y.shape != (x.shape[0], 1):
        raise ValueError("targets must have shape (N,) or (N, 1)")

    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("inputs and targets must be finite")

    if (y < 0).any():
        raise ValueError("request rate targets must be nonnegative")

    return TensorDataset(x, y)


def _run_epoch(model, loader, optimizer=None) -> float:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    count = 0

    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            if training:
                optimizer.zero_grad()

            predictions = model(inputs)

            if predictions.shape != targets.shape:
                raise ValueError("model must return shape (batch, 1)")

            loss = nn.functional.mse_loss(predictions, targets)

            if not torch.isfinite(loss):
                raise ValueError("training or validation loss is not finite")

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(inputs)
            count += len(inputs)

    return total_loss / count


def train_model(
    model_factory: Callable[[], nn.Module],
    train_x,
    train_y,
    validation_x,
    validation_y,
    config: TrainingConfig = TrainingConfig(),
) -> TrainingResult:
    """Train on CPU and restore the checkpoint with the lowest validation MSE."""

    train_data = _dataset(train_x, train_y)
    validation_data = _dataset(validation_x, validation_y)

    if train_data.tensors[0].shape[1:] != validation_data.tensors[0].shape[1:]:
        raise ValueError("training and validation input shapes must match")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)

        generator = torch.Generator().manual_seed(config.seed)

        train_loader = DataLoader(
            train_data,
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
        )

        validation_loader = DataLoader(
            validation_data,
            batch_size=config.batch_size,
        )

        model = model_factory().cpu()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
        )

        history = []
        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        stale_epochs = 0

        for epoch in range(1, config.epochs + 1):
            training_mse = _run_epoch(model, train_loader, optimizer)
            validation_mse = _run_epoch(model, validation_loader)

            history.append(
                EpochMetrics(epoch, training_mse, validation_mse)
            )

            if validation_mse < best_loss:
                best_loss = validation_mse
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1

                if stale_epochs >= config.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()

    return TrainingResult(model, history, best_epoch)