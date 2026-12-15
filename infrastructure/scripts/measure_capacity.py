"""Find how many requests per second one backend instance can handle.

It sends more and more traffic until the instance can't keep up (errors,
too slow, or below 95% of the target rate). The answer is CAPACITY_PER_INSTANCE_RPS.

Run (backend must be running):
  python infrastructure/scripts/measure_capacity.py --rates 10 20 40 80 --duration 30

Add --concurrency N to record the Cloud Run concurrency setting (80, 10, 5 or 2).
A laptop result is only a first guess; the real number comes from Cloud Run.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "workload" / "generator.py"

PATTERNS = {
    "total": re.compile(r"Total requests:\s*(\d+)"),
    "failed": re.compile(r"Failed requests:\s*(\d+)"),
    "throughput": re.compile(r"Actual average throughput:\s*([\d.]+)"),
    "avg_ms": re.compile(r"Average latency:\s*([\d.]+)"),
    "p95_ms": re.compile(r"P95 latency:\s*([\d.]+)"),
}


def run_once(url: str, rate: int, duration: int) -> dict:
    cmd = [
        sys.executable,
        str(GENERATOR),
        "--url", url,
        "--scenario", "constant",
        "--duration", str(duration),
        "--base-rate", str(rate),
        "--peak-rate", str(rate),
        "--workers", str(max(50, rate * 2)),
        "--skip-controller-metrics",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    row = {"target_rps": rate}
    for key, pattern in PATTERNS.items():
        m = pattern.search(out)
        if not m:
            raise RuntimeError(f"could not parse '{key}' from generator output:\n{out[-800:]}")
        row[key] = float(m.group(1))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="Cloud Run max concurrency the target was deployed with (recorded in the CSV)")
    ap.add_argument("--rates", type=int, nargs="+", default=[10, 20, 40, 80, 120, 160, 200])
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--slo-ms", type=float, default=None, help="p95 limit; default 2x lowest-rate p95")
    ap.add_argument("--label", default="local-docker", help="where this was measured, e.g. cloud-run")
    ap.add_argument("--out", default=str(REPO / "results" / "capacity"))
    args = ap.parse_args()

    rows, slo = [], args.slo_ms
    for rate in sorted(args.rates):
        print(f"-> {rate} RPS for {args.duration} s ...", flush=True)
        row = run_once(args.url, rate, args.duration)
        if slo is None:
            slo = 2 * row["p95_ms"]
            print(f"   SLO set to 2 x baseline p95 = {slo:.1f} ms")
        row["keeps_up"] = (row["failed"] == 0 and row["throughput"] >= 0.95 * rate
                           and row["p95_ms"] <= slo)
        rows.append(row)
        print(f"   throughput {row['throughput']:.1f}, p95 {row['p95_ms']:.1f} ms, "
              f"failed {row['failed']:.0f} -> {'OK' if row['keeps_up'] else 'SATURATED'}")
        if not row["keeps_up"]:
            break  # no point trying higher rates

    ok = [r["target_rps"] for r in rows if r["keeps_up"]]
    capacity = max(ok) if ok else None

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    conc = f"_c{args.concurrency}" if args.concurrency else ""
    path = out_dir / f"capacity_{args.label}{conc}_{stamp}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["slo_ms", "label", "concurrency"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "slo_ms": round(slo, 1), "label": args.label,
                        "concurrency": args.concurrency})

    print(f"\nSaved {path}")
    if capacity is None:
        print("The lowest rate already saturated the instance: try lower --rates.")
    else:
        print(f"Highest sustained rate: {capacity} RPS (p95 SLO {slo:.1f} ms)")
        print(f"Set CAPACITY_PER_INSTANCE_RPS={capacity}  (measured: {args.label})")


if __name__ == "__main__":
    main()
