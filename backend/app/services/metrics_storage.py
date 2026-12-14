
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

METRICS_DIRECTORY = PROJECT_ROOT / "ml" / "data" / "raw"

METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)

# Keep the original dataset unchanged.
METRICS_FILE = METRICS_DIRECTORY / "workload_metrics_v3.csv"

FIELDNAMES = [
    "timestamp",
    "interval_seconds",
    "source",
    "experiment_id",
    "scenario",
    "request_count",
    "request_rate",
    "avg_latency_ms",
    "p95_latency_ms",
    "error_rate",
    "cpu_utilisation",
    "memory_utilisation",
    "active_instances",
]


def save_metrics(metrics: dict):
    """Append one metrics record to the historical CSV file."""

    file_exists = METRICS_FILE.exists()

    with METRICS_FILE.open("a", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=FIELDNAMES,
        )

        if not file_exists or METRICS_FILE.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(metrics)
