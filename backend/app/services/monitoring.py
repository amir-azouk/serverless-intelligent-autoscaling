
import threading
from datetime import datetime, timezone

import psutil


class MonitoringService:
    def __init__(self):
        self.lock = threading.Lock()
        self.request_count = 0
        self.error_count = 0
        self.latencies = []

    def record_request(self, latency_ms: float, status_code: int):
        """Record a completed order-processing request."""

        with self.lock:
            self.request_count += 1
            self.latencies.append(latency_ms)

            if status_code >= 400:
                self.error_count += 1

    def collect_metrics(
        self,
        interval_seconds: float,
        source: str = "simulated_workload",
    ):
        """Calculate and reset metrics for the completed interval."""

        with self.lock:
            request_count = self.request_count
            error_count = self.error_count
            latencies = self.latencies.copy()

            self.request_count = 0
            self.error_count = 0
            self.latencies = []

        if latencies:
            sorted_latencies = sorted(latencies)

            p95_index = max(
                0,
                int(len(sorted_latencies) * 0.95 + 0.999999) - 1
            )

            average_latency = sum(latencies) / len(latencies)
            p95_latency = sorted_latencies[p95_index]
        else:
            average_latency = 0.0
            p95_latency = 0.0

        safe_interval = max(interval_seconds, 0.001)

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "interval_seconds": round(interval_seconds, 2),
            "source": source,
            "request_count": request_count,
            "request_rate": round(
                request_count / safe_interval, 2
            ),
            "avg_latency_ms": round(average_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),
            "error_rate": round(
                error_count / request_count, 4
            ) if request_count else 0.0,
            "cpu_utilisation": psutil.cpu_percent(interval=None),
            "memory_utilisation": psutil.virtual_memory().percent,
            "active_instances": None,
        }


monitoring_service = MonitoringService()
