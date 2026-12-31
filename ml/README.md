# Workload Forecasting Pipeline

This folder contains the workload forecasting pipeline and its separate
environment.

## Setup

From the repository root:

```bash
python3 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r ml/requirements.txt
```

Verified locally with Python 3.11.1 and PyTorch 2.15.0; MPS was available on
this Mac.

## Data

The backend writes new workload metrics to
`ml/data/raw/workload_metrics_v4.csv`. This is the canonical ML dataset.
The loader requires `timestamp`, `interval_seconds`, `source`,
`experiment_id`, `scenario`, and `request_rate`. It selects
`simulated_workload` rows and skips rows whose `request_rate` is null.

Observations are sorted within each experiment. Duplicate timestamps across
different experiments are allowed. Windows never cross experiment boundaries.
Each input contains the previous 12 five-second observations. Its target is
the mean request rate over the following 12 observations, a 60-second forecast.

Training, validation, and test sets contain separate whole experiments,
assigned chronologically within each of the five scenarios. Each scenario
needs at least three independent experiments, with at least 24 contiguous
usable rows in every experiment assigned to a split.

Run training from the repository root with

```bash
python -m ml.train --csv ml/data/raw/workload_metrics_v4.csv --output-dir ml/artifacts/run-001
```

## Tests

```bash
python -m pytest -q tests/test_ml_*.py
```
