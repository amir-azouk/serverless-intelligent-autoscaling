
import argparse
import json
import math
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scenarios import SUPPORTED_SCENARIOS, get_request_rate


def send_order(
    url: str,
    experiment_id: str,
    scenario: str,
) -> tuple[bool, float, int | None]:
    """Send one simulated order and measure its response time."""

    payload = {
        "product_id": "load-test-product",
        "quantity": 1,
    }

    request = Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Experiment-ID": experiment_id,
            "X-Scenario": scenario,
        },        
        method="POST",
    )

    start_time = time.perf_counter()

    try:
        with urlopen(request, timeout=10) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000

            return (
                200 <= response.status < 300,
                latency_ms,
                response.status,
            )

    except HTTPError as error:
        latency_ms = (time.perf_counter() - start_time) * 1000
        return False, latency_ms, error.code

    except (URLError, TimeoutError, OSError):
        latency_ms = (time.perf_counter() - start_time) * 1000
        return False, latency_ms, None


def run_workload(args):
    """Generate requests according to the selected traffic scenario."""

    url = args.url.rstrip("/") + "/orders"
    experiment_id = str(uuid.uuid4())

    futures = []
    start_time = time.monotonic()

    print("\nStarting workload generator")
    print(f"Scenario: {args.scenario}")
    print(f"Duration: {args.duration} seconds")
    print(f"Base rate: {args.base_rate} requests/second")
    print(f"Peak rate: {args.peak_rate} requests/second")
    print(f"Target endpoint: {url}\n")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for second in range(args.duration):
            second_start = start_time + second

            request_rate = get_request_rate(
                scenario=args.scenario,
                elapsed_seconds=second,
                duration_seconds=args.duration,
                base_rate=args.base_rate,
                peak_rate=args.peak_rate,
            )

            print(
                f"Second {second + 1}/{args.duration}: "
                f"targeting {request_rate} requests/second"
            )

            # Spread requests throughout the second rather than
            # submitting the entire second's workload at once.
            for request_number in range(request_rate):
                target_time = second_start + (
                    request_number / request_rate
                )

                delay = target_time - time.monotonic()

                if delay > 0:
                    time.sleep(delay)

                futures.append(
                    executor.submit(
                        send_order,
                        url,
                        experiment_id,
                        args.scenario,
                    )
                )

        results = [future.result() for future in as_completed(futures)]

    total_time = time.monotonic() - start_time

    successful = sum(1 for success, _, _ in results if success)
    failed = len(results) - successful

    latencies = [latency for _, latency, _ in results]

    print("\n========== Workload Summary ==========")
    print(f"Scenario: {args.scenario}")
    print(f"Total requests: {len(results)}")
    print(f"Successful requests: {successful}")
    print(f"Failed requests: {failed}")
    print(f"Actual average throughput: {len(results) / total_time:.2f} requests/sec")
    print(f"Experiment ID: {experiment_id}")

    if latencies:
        sorted_latencies = sorted(latencies)
        p95_index = math.ceil(0.95 * len(sorted_latencies)) - 1

        print(f"Average latency: {statistics.mean(latencies):.2f} ms")
        print(f"P95 latency: {sorted_latencies[p95_index]:.2f} ms")

    print(f"Total elapsed time: {total_time:.2f} seconds")
    print("======================================\n")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate simulated traffic for autoscaling experiments."
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Base URL of the application.",
    )

    parser.add_argument(
        "--scenario",
        choices=SUPPORTED_SCENARIOS,
        default="constant",
        help="Traffic scenario to simulate.",
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Workload duration in seconds.",
    )

    parser.add_argument(
        "--base-rate",
        type=int,
        default=5,
        help="Normal request rate per second.",
    )

    parser.add_argument(
        "--peak-rate",
        type=int,
        default=30,
        help="High request rate per second.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=50,
        help="Maximum number of concurrent request workers.",
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be greater than zero.")

    if args.base_rate < 0 or args.peak_rate < args.base_rate:
        parser.error("Rates must satisfy 0 <= base-rate <= peak-rate.")

    if args.workers <= 0:
        parser.error("--workers must be greater than zero.")

    if args.peak_rate > args.workers:
        parser.error("--workers must be at least as large as --peak-rate.")

    return args


if __name__ == "__main__":
    arguments = parse_arguments()
    run_workload(arguments)
