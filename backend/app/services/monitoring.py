
import threading
from datetime import datetime, timezone

import psutil


class MonitoringService:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = {}
        self.experiments = {}

        # Track the actual start of the first collection window.
        self.last_collection_at = datetime.now(timezone.utc)

    def start_experiment(
        self,
        experiment_id: str,
        scenario: str,
    ):
        """Register the start of a workload experiment."""

        start_timestamp = datetime.now(timezone.utc)
        key = (experiment_id, scenario)

        with self.lock:
            if key in self.experiments:
                raise ValueError("Experiment already exists.")

            self.experiments[key] = {
                "start_time": start_timestamp,
                "end_time": None,
            }

        return start_timestamp

    def end_experiment(
        self,
        experiment_id: str,
        scenario: str,
    ):
        """Register the completion of a workload experiment."""

        end_timestamp = datetime.now(timezone.utc)
        key = (experiment_id, scenario)

        with self.lock:
            experiment = self.experiments.get(key)

            if experiment is None:
                raise ValueError("Experiment not found.")

            if experiment["end_time"] is not None:
                raise ValueError("Experiment has already ended.")

            experiment["end_time"] = end_timestamp

        return end_timestamp

    def record_request(
        self,
        latency_ms: float,
        status_code: int,
        experiment_id: str | None,
        scenario: str | None,
    ):
        """Record a request against its experiment and scenario."""

        request_timestamp = datetime.now(timezone.utc)
        key = (experiment_id, scenario)

        with self.lock:
            if key not in self.requests:
                self.requests[key] = {
                    "request_count": 0,
                    "error_count": 0,
                    "latencies": [],
                    "first_request_at": request_timestamp,
                    "last_request_at": request_timestamp,
                }

            record = self.requests[key]
            record["request_count"] += 1
            record["latencies"].append(latency_ms)
            record["last_request_at"] = request_timestamp

            if status_code >= 400:
                record["error_count"] += 1

    
    def collect_metrics(
        self,
        interval_seconds: float,
        source: str = "simulated_workload",
    ):
        """Calculate metrics separately for each experiment."""

        window_end = datetime.now(timezone.utc)

        with self.lock:
            window_start = self.last_collection_at
            self.last_collection_at = window_end

            # Swap the request buffer so new requests can be recorded
            # while the current batch is processed.
            requests = self.requests
            self.requests = {}

            experiments = self.experiments.copy()

        metrics_records = []

        # Include experiments that overlap this collection window,
        # even when they received zero requests.
        active_experiments = set()

        for key, experiment in experiments.items():
            experiment_start = experiment["start_time"]
            experiment_end = experiment["end_time"] or window_end

            overlap_start = max(window_start, experiment_start)
            overlap_end = min(window_end, experiment_end)

            if overlap_end > overlap_start:
                active_experiments.add(key)

        # Also retain any request records without registered lifecycle data.
        experiment_keys = set(requests.keys()) | active_experiments

        for experiment_id, scenario in experiment_keys:
            key = (experiment_id, scenario)
            experiment = experiments.get(key)

            # Use an empty record when an experiment received no requests.
            record = requests.get(key, {
                "request_count": 0,
                "error_count": 0,
                "latencies": [],
                "first_request_at": None,
                "last_request_at": None,
            })

            request_count = record["request_count"]

            if experiment is not None:
                experiment_start = experiment["start_time"]
                experiment_end = experiment["end_time"] or window_end

                overlap_start = max(window_start, experiment_start)
                overlap_end = min(window_end, experiment_end)

                overlap_seconds = max(
                    0.0,
                    (overlap_end - overlap_start).total_seconds(),
                )

                request_rate = (
                    round(request_count / overlap_seconds, 2)
                    if overlap_seconds > 0
                    else None
                )

            else:
                # Preserve existing behaviour for requests without
                # registered experiment lifecycle data.
                safe_interval = max(interval_seconds, 0.001)
                overlap_seconds = safe_interval
                request_rate = round(
                    request_count / safe_interval, 2
                )

            latencies = record["latencies"]
            sorted_latencies = sorted(latencies)

            if latencies:
                p95_index = max(
                    0,
                    int(len(sorted_latencies) * 0.95 + 0.999999) - 1,
                )
                average_latency = sum(latencies) / len(latencies)
                p95_latency = sorted_latencies[p95_index]
            else:
                average_latency = 0.0
                p95_latency = 0.0

            first_request_at = record["first_request_at"]
            last_request_at = record["last_request_at"]

            if first_request_at is not None and last_request_at is not None:
                observed_request_span = (
                    last_request_at - first_request_at
                ).total_seconds()

                observed_request_rate = (
                    request_count / observed_request_span
                    if observed_request_span > 0
                    else None
                )
            else:
                observed_request_span = 0.0
                observed_request_rate = None

            metrics_records.append({
                "timestamp": window_end.isoformat(),
                "interval_seconds": round(interval_seconds, 2),
                "source": source,
                "experiment_id": experiment_id,
                "scenario": scenario,
                "request_count": request_count,
                "request_rate": request_rate,
                "observed_request_span_seconds": round(
                    observed_request_span, 4
                ),
                "observed_request_rate": (
                    round(observed_request_rate, 2)
                    if observed_request_rate is not None
                    else None
                ),
                "first_request_at": (
                    first_request_at.isoformat()
                    if first_request_at is not None
                    else None
                ),
                "last_request_at": (
                    last_request_at.isoformat()
                    if last_request_at is not None
                    else None
                ),
                "avg_latency_ms": round(average_latency, 2),
                "p95_latency_ms": round(p95_latency, 2),
                "error_rate": (
                    round(record["error_count"] / request_count, 4)
                    if request_count
                    else 0.0
                ),
                "cpu_utilisation": round(
                    psutil.cpu_percent(interval=None) / 100, 4
                ),
                "memory_utilisation": round(
                    psutil.virtual_memory().percent / 100, 4
                ),
                "active_instances": None,
            })

        # Remove completed experiments only after their buffered
        # requests have been collected.
        with self.lock:
            for key, experiment in list(self.experiments.items()):
                end_time = experiment["end_time"]

                if (
                    end_time is not None
                    and end_time <= window_end
                    and key not in self.requests
                ):
                    del self.experiments[key]

        return metrics_records



monitoring_service = MonitoringService()
