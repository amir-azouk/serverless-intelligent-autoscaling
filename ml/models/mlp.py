from torch import nn

from ml.models.base import SequenceForecasterBase


class MLPForecaster(SequenceForecasterBase):
    #MLP that forecasts the mean rate for the next 60 seconds."""

    def __init__(
        self,
        input_steps: int = 12,
        input_features: int = 1,
        hidden_sizes: tuple[int, ...] = (64, 32),
    ) -> None:
        super().__init__(input_steps, input_features)

        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive sizes")

        layers: list[nn.Module] = []
        previous_size = input_steps * input_features

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(previous_size, hidden_size),
                nn.ReLU(),
            ])
            previous_size = hidden_size

        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(previous_size, 1)

    def forward(self, inputs):
        self._validate_input(inputs)

        flattened = inputs.flatten(start_dim=1)
        raw_forecast = self.output_layer(self.hidden_layers(flattened))
        return self.output_activation(raw_forecast)