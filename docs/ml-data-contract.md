# Member 2 workload and prediction contract

## CSV input

The canonical training and evaluation dataset is
`ml/data/raw/workload_metrics_v4.csv`. Its columns include `timestamp`,
`interval_seconds`, `source`, `experiment_id`, `scenario`, `request_count`,
`request_rate`, latency and error metrics, CPU and memory utilisation, and
instance metrics.

The ML loader requires `timestamp`, `interval_seconds`, `source`,
`experiment_id`, `scenario`, and `request_rate`. It selects only
`simulated_workload` rows. Rows with a null `request_rate` are skipped. All
other request rates must be finite and nonnegative. Sampling intervals must be
within 0.5 seconds of five seconds.

Rows are sorted by experiment and timestamp, so equal timestamps from separate
experiments are valid. Timestamps must increase within each experiment.
Windows never cross an experiment boundary. Each input uses the preceding 12
observations; its target is the mean request rate over the following 12
observations, representing the next 60 seconds.

Training, validation, and test sets are assigned by whole experiment,
chronologically within each scenario. All five workload scenarios must be
present, and each scenario needs at least three independent experiments. Each
experiment assigned to a split must contain at least 24 contiguous usable rows
to produce a forecast window. Model weights and consensus weights are selected
using training and validation data. Final metrics use held-out test
experiments.

## Prediction output

The eventual response follows `PredictionResponse` in `ml/contracts.py`:

- `mlp_prediction`, `lstm_prediction`, and `cnn_prediction`: expert forecasts.
- `consensus_prediction`: average requests per second over the next 60 seconds.
- `prediction_horizon_seconds`: 60.
- `unit`: `requests_per_second`.
- `timestamp`: timezone-aware forecast time.

The prediction API runs at `http://127.0.0.1:8003/api/v1/predictions` and uses
the controller's `PredictionRequest` and `PredictionInput` contracts.
