
import argparse
import json
import math
import statistics
import time
import uuid
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from scenarios import SUPPORTED_SCENARIOS, get_request_rate

def post_json(url: str, payload: dict) -> dict:
    """Send a JSON POST request and return the response."""

    request = Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def start_experiment(base_url: str, experiment_id: str, scenario: str):
    """Register an experiment with the backend."""

    url = base_url.rstrip("/") + "/experiments/start"

    return post_json(
        url,
        {
            "experiment_id": experiment_id,
            "scenario": scenario,
        },
    )


def end_experiment(base_url: str, experiment_id: str, scenario: str):
    """Register the completion of an experiment with the backend."""

    url = base_url.rstrip("/") + "/experiments/end"

    return post_json(
        url,
        {
            "experiment_id": experiment_id,
            "scenario": scenario,
        },
    )


def send_metrics(controller_url: str, metrics: dict):
    """Send one metrics snapshot to the autoscaling controller."""

    url = controller_url.rstrip("/") + "/metrics"

    return post_json(url, metrics)


def send_order(
    url: str,
    experiment_id: str,
    scenario: str,
) -> tuple[bool, float, int | None, float, str]:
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
                time.monotonic(),
                datetime.now(timezone.utc).isoformat(),
            )

    except HTTPError as error:
        latency_ms = (time.perf_counter() - start_time) * 1000
        return (
            False,
            latency_ms,
            error.code,
            time.monotonic(),
            datetime.now(timezone.utc).isoformat(),
        )

    except (URLError, TimeoutError, OSError):
        latency_ms = (time.perf_counter() - start_time) * 1000
        return (
            False,
            latency_ms,
            None,
            time.monotonic(),
            datetime.now(timezone.utc).isoformat(),
        )

def build_metrics_snapshot(
    results: list[tuple[bool, float, int | None, float, str]],
    experiment_id: str,
    scenario: str,
    interval_seconds: float,
) -> dict:
    """Build one controller-compatible metrics snapshot."""

    completed_count = len(results)

    successful_count = sum(
        1 for success, _, _, _, _ in results if success
    )

    failed_count = completed_count - successful_count

    latencies = [latency for _, latency, _, _, _ in results]

    if latencies:
        sorted_latencies = sorted(latencies)
        p95_index = math.ceil(0.95 * len(sorted_latencies)) - 1

        average_latency = statistics.mean(latencies)
        p95_latency = sorted_latencies[p95_index]
    else:
        average_latency = 0.0
        p95_latency = 0.0

    request_rate = completed_count / interval_seconds
    error_rate = failed_count / completed_count if completed_count else 0.0


    return {
        "schema_version": "1.0",
        "source": "simulated_workload",
        "experiment_id": experiment_id,
        "scenario": scenario,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "interval_seconds": interval_seconds,
        "request_count": completed_count,
        "request_rate": round(request_rate, 4),
        "avg_latency_ms": round(average_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "error_rate": round(error_rate, 4),
        "cpu_utilisation": None,
        "memory_utilisation": None,
        "active_instances": None,
    }


def run_workload(args):
    """Generate workload and send fixed five-second metrics windows."""

    url = args.url.rstrip("/") + "/orders"
    experiment_id = str(uuid.uuid4())

    all_results = []
    pending_futures = set()
    window_results = {}

    start_time = time.monotonic()
    next_window_index = 0

    print("\nStarting workload generator")
    print(f"Scenario: {args.scenario}")
    print(f"Duration: {args.duration} seconds")
    print(f"Base rate: {args.base_rate} requests/second")
    print(f"Peak rate: {args.peak_rate} requests/second")
    print(f"Target endpoint: {url}")
    if args.skip_controller_metrics:
        print("Controller metrics: disabled")
    else:
        print(f"Controller: {args.controller_url}")
    print(f"Experiment ID: {experiment_id}\n")

    experiment_started = False

    def collect_completed_requests():
        """Collect completed requests and assign them by completion time."""

        completed = [
            future for future in pending_futures
            if future.done()
        ]

        for future in completed:
            result = future.result()
            pending_futures.remove(future)
            all_results.append(result)

            completion_time = result[3]
            window_index = max(
                0,
                int((completion_time - start_time) // 5)
            )

            window_results.setdefault(window_index, []).append(result)

    def send_window_metrics(window_index):
        """Send one complete five-second observation window."""

        results = window_results.pop(window_index, [])

        metrics = build_metrics_snapshot(
            results=results,
            experiment_id=experiment_id,
            scenario=args.scenario,
            interval_seconds=5.0,
        )

        if not args.skip_controller_metrics:
            send_metrics(args.controller_url, metrics)

            print(
                f"Metrics sent for window {window_index + 1}: "
                f"{metrics['request_count']} completed requests, "
                f"{metrics['request_rate']:.2f} requests/sec"
            )
        else:
            print(
                f"Controller reporting skipped for window {window_index + 1}"
            )

    def flush_completed_windows():
        """Send every five-second window whose boundary has passed."""

        nonlocal next_window_index

        collect_completed_requests()

        current_time = time.monotonic()

        while current_time >= start_time + (
            (next_window_index + 1) * 5
        ):
            send_window_metrics(next_window_index)
            next_window_index += 1

    try:
        start_experiment(
            args.url,
            experiment_id,
            args.scenario,
        )
        experiment_started = True

        print("Experiment registered successfully.")

        with ThreadPoolExecutor(max_workers=args.workers) as executor:

            # Generate requests according to the selected scenario.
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

                for request_number in range(request_rate):

                    target_time = second_start + (
                        request_number / request_rate
                    )

                    while True:
                        flush_completed_windows()

                        current_time = time.monotonic()
                        delay = target_time - current_time

                        if delay <= 0:
                            break

                        time.sleep(min(0.05, delay))

                    future = executor.submit(
                        send_order,
                        url,
                        experiment_id,
                        args.scenario,
                    )

                    pending_futures.add(future)

            # Collect remaining requests after traffic generation.
            while pending_futures:
                flush_completed_windows()
                time.sleep(0.05)

            collect_completed_requests()

            # Finish any additional complete window containing
            # requests that completed after traffic generation ended.
            if window_results:
                last_window_index = max(window_results)

                while next_window_index <= last_window_index:
                    window_end = start_time + (
                        (next_window_index + 1) * 5
                    )

                    remaining = window_end - time.monotonic()

                    if remaining > 0:
                        time.sleep(remaining)

                    flush_completed_windows()

    finally:
        if experiment_started:
            end_experiment(
                args.url,
                experiment_id,
                args.scenario,
            )
            print("Experiment ended successfully.")

    # Calculate the final workload summary.
    total_time = time.monotonic() - start_time

    successful = sum(
        1 for success, _, _, _, _ in all_results if success
    )

    failed = len(all_results) - successful

    latencies = [
        latency for _, latency, _, _, _ in all_results
    ]

    print("\n========== Workload Summary ==========")
    print(f"Scenario: {args.scenario}")
    print(f"Total requests: {len(all_results)}")
    print(f"Successful requests: {successful}")
    print(f"Failed requests: {failed}")

    if total_time > 0:
        print(
            f"Actual average throughput: "
            f"{len(all_results) / total_time:.2f} requests/sec"
        )

    print(f"Experiment ID: {experiment_id}")

    if latencies:
        sorted_latencies = sorted(latencies)
        p95_index = math.ceil(0.95 * len(sorted_latencies)) - 1

        print(
            f"Average latency: "
            f"{statistics.mean(latencies):.2f} ms"
        )

        print(
            f"P95 latency: "
            f"{sorted_latencies[p95_index]:.2f} ms"
        )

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
    
    parser.add_argument(
    "--controller-url",
    default="http://127.0.0.1:8001",
    help="Base URL of the autoscaling controller.",
    )

    parser.add_argument(
        "--skip-controller-metrics",
        action="store_true",
        help="Skip sending metrics to the autoscaling controller.",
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
