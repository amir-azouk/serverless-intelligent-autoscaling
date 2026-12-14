# Member 2 workload and prediction contract

## CSV input

The current backend output is
`ml/data/raw/workload_metrics_v3.csv`. Its columns include `timestamp`,
`interval_seconds`, `source`, `experiment_id`, `scenario`, `request_count`,
`request_rate`, `avg_latency_ms`, `p95_latency_ms`, `error_rate`,
`cpu_utilisation`, `memory_utilisation`, and `active_instances`.

The preprocessor requires `timestamp`, `interval_seconds`, `source`, and
`request_rate`. It selects `simulated_workload` rows and allows small timing
variation around five seconds. The tracked legacy CSV does not contain
`source` or `interval_seconds`.

The first preprocessing milestone uses only `request_rate`. Each input uses
the previous 12 observations; the target is the mean `request_rate` over the
following 12 observations.

In this CSV, CPU and memory utilisation are percentages. The first
preprocessing milestone does not use them as model features.

## Prediction output

The eventual response follows `PredictionResponse` in `ml/contracts.py`:

- `mlp_prediction`, `lstm_prediction`, and `cnn_prediction`: expert forecasts.
- `consensus_prediction`: average requests per second over the next 60 seconds.
- `prediction_horizon_seconds`: 60.
- `unit`: `requests_per_second`.
- `timestamp`: timezone-aware forecast time.

The API service and local port will be coordinated with Member 3.