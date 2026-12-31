import torch
from torch import nn


class SequenceForecasterBase(nn.Module):
    # Shared input checks and non-negative forecast activation.

    def __init__(self, input_steps: int = 12, input_features: int = 1) -> None:
        super().__init__()

        if input_steps <= 0:
            raise ValueError("input_steps must be positive")
        if input_features <= 0:
            raise ValueError("input_features must be positive")

        self.input_steps = input_steps
        self.input_features = input_features
        self.output_activation = nn.Softplus()

    def _validate_input(self, inputs: torch.Tensor) -> None:
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor")

        if inputs.ndim != 3:
            raise ValueError(
                "inputs must have shape "
                f"(batch, {self.input_steps}, {self.input_features}); "
                f"received {tuple(inputs.shape)}"
            )

        expected = (self.input_steps, self.input_features)
        actual = (inputs.shape[1], inputs.shape[2])

        if actual != expected:
            raise ValueError(
                f"Expected input shape (batch, {expected[0]}, {expected[1]}), "
                f"received {tuple(inputs.shape)}"
            )

        if not inputs.is_floating_point():
            raise TypeError("inputs must use a floating-point dtype")