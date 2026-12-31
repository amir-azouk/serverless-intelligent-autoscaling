from torch import nn

from ml.models.base import SequenceForecasterBase


class CNN1DForecaster(SequenceForecasterBase):
    # 1D CNN that forecasts the mean rate for the next 60 seconds.

    def __init__(
        self,
        input_steps: int = 12,
        input_features: int = 1,
        channels: int = 32,
    ) -> None:
        super().__init__(input_steps, input_features)

        if channels <= 0:
            raise ValueError("channels must be positive")

        self.convolution = nn.Sequential(
            nn.Conv1d(
                in_channels=input_features,
                out_channels=channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv1d(
                in_channels=channels,
                out_channels=channels * 2,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.output_layer = nn.Linear(channels * 2, 1)

    def forward(self, inputs):
        self._validate_input(inputs)

        # Conv1d expects (batch, channels, sequence_length).
        channels_first = inputs.transpose(1, 2)
        features = self.convolution(channels_first).squeeze(-1)
        raw_forecast = self.output_layer(features)
        return self.output_activation(raw_forecast)