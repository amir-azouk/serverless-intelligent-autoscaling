from torch import nn

from ml.models.base import SequenceForecasterBase


class LSTMForecaster(SequenceForecasterBase):
    #LSTM that forecasts the mean rate for the next 60 seconds.

    def __init__(
        self,
        input_steps: int = 12,
        input_features: int = 1,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(input_steps, input_features)

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.lstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        self._validate_input(inputs)

        sequence_output, _ = self.lstm(inputs)
        final_step = sequence_output[:, -1, :]
        raw_forecast = self.output_layer(final_step)
        return self.output_activation(raw_forecast)