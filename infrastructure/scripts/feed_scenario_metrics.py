"""Test only: send fake metrics rows to the controller every 5 s.

Used to check the pipeline works before Amir's real metrics are connected.
Don't use its output as experiment results.

Run:
  python infrastructure/scripts/feed_scenario_metrics.py --scenario spike
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workload.scenarios import SUPPORTED_SCENARIOS, get_request_rate  # noqa: E402

INTERVAL_S = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="http://127.0.0.1:8001")
    ap.add_argument("--scenario", choices=SUPPORTED_SCENARIOS, default="spike")
    ap.add_argument("--duration", type=int, default=300)
    ap.add_argument("--base-rate", type=int, default=5)
    ap.add_argument("--peak-rate", type=int, default=60)
    ap.add_argument("--service", default="intelligent-autoscaling-api")
    args = ap.parse_args()

    start = time.monotonic()
    while True:
        elapsed = (time.monotonic() - start) % args.duration
        rate = sum(get_request_rate(args.scenario, elapsed - k, args.duration,
                                    args.base_rate, args.peak_rate)
                   for k in range(INTERVAL_S)) / INTERVAL_S
        row = {
            "source": "simulated_workload",
            "service": args.service,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "interval_seconds": INTERVAL_S,
            "request_rate": rate,
            "request_count": round(rate * INTERVAL_S),
        }
        req = urllib.request.Request(args.controller.rstrip("/") + "/metrics",
                                     data=json.dumps(row).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=3).read()
            print(f"t={elapsed:5.0f}s rate={rate:6.1f} RPS -> posted", flush=True)
        except Exception as exc:
            print(f"post failed: {exc}", flush=True)
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
