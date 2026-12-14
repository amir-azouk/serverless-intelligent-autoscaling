
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = PROJECT_ROOT / "ml" / "data" / "raw" / "workload_metrics_v3.csv"
OUTPUT_DIRECTORY = PROJECT_ROOT / "ml" / "data" / "processed"

OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

# Load and group records by experiment
experiments = defaultdict(list)

with CSV_FILE.open("r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        experiments[row["experiment_id"]].append(row)


# Plot request rate for each experiment
plt.figure(figsize=(12, 7))

for experiment_id, records in experiments.items():
    records.sort(key=lambda row: datetime.fromisoformat(row["timestamp"]))

    start_time = datetime.fromisoformat(records[0]["timestamp"])

    elapsed_seconds = [
        (datetime.fromisoformat(row["timestamp"]) - start_time).total_seconds()
        for row in records
    ]

    request_rates = [
        float(row["request_rate"]) for row in records
    ]

    scenario = records[0]["scenario"]

    plt.plot(
        elapsed_seconds,
        request_rates,
        marker="o",
        linewidth=2,
        label=scenario.replace("_", " ").title(),
    )


plt.title("Request Rate Across Workload Scenarios")
plt.xlabel("Elapsed Time (seconds)")
plt.ylabel("Request Rate (requests/second)")
plt.legend(title="Workload Scenario")
plt.grid(True, alpha=0.3)
plt.tight_layout()

output_file = OUTPUT_DIRECTORY / "workload_scenarios.png"
plt.savefig(output_file, dpi=300)

print(f"Visualisation saved to: {output_file}")

plt.show()
