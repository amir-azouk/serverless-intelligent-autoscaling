# Member 2 ML pipeline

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
`ml/data/raw/workload_metrics_v3.csv`. The preprocessor selects rows whose
`source` is `simulated_workload`. It uses `request_rate` as its first feature.

Each input window contains the previous 12 observations. Its target is the
mean request rate over the following 12 observations.

## Tests

```bash
python -m pytest -q tests/test_ml_preprocessing.py
```