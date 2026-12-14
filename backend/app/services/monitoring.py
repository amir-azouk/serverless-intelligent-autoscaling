
import threading
from datetime import datetime, timezone

import psutil


class MonitoringService:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = {}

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

        with self.lock:
            requests = self.requests
            self.requests = {}

        safe_interval = max(interval_seconds, 0.001)
        metrics_records = []

        for (experiment_id, scenario), record in requests.items():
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

            observed_request_span = (
                last_request_at - first_request_at
            ).total_seconds()

            observed_request_rate = (
                record["request_count"] / observed_request_span
                if observed_request_span > 0
                else None
            )

            request_count = record["request_count"]

            metrics_records.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "interval_seconds": round(interval_seconds, 2),
                "source": source,
                "experiment_id": experiment_id,
                "scenario": scenario,
                "request_count": request_count,
                "request_rate": round(
                    request_count / safe_interval, 2
                ),
                "observed_request_span_seconds": round(
                    observed_request_span, 4
                ),
                "observed_request_rate": (
                    round(observed_request_rate, 2)
                    if observed_request_rate is not None
                    else None
                ),
                "first_request_at": first_request_at.isoformat(),
                "last_request_at": last_request_at.isoformat(),
                "avg_latency_ms": round(average_latency, 2),
                "p95_latency_ms": round(p95_latency, 2),
                "error_rate": round(
                    record["error_count"] / request_count, 4
                ) if request_count else 0.0,
                "cpu_utilisation": psutil.cpu_percent(interval=None),
                "memory_utilisation": psutil.virtual_memory().percent,
                "active_instances": None,
            })

        return metrics_records


monitoring_service = MonitoringService()
