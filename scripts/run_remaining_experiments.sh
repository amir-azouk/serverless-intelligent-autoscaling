#!/bin/bash

set -u

BASE_DIR="$(pwd)"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULT_DIR="$BASE_DIR/results/batch_$TIMESTAMP"

mkdir -p "$RESULT_DIR"

SCENARIOS=("spike" "bursty" "sudden_drop")

echo "=========================================="
echo "  REMAINING AUTOSCALING EXPERIMENTS"
echo "=========================================="
echo "Results directory: $RESULT_DIR"
echo ""

# Check that the required services are running.
for SERVICE in \
  "http://127.0.0.1:8000/health" \
  "http://127.0.0.1:8003/health" \
  "http://127.0.0.1:8001/health"
do
    if ! curl -fsS "$SERVICE" > /dev/null; then
        echo "ERROR: A required service is unavailable: $SERVICE"
        exit 1
    fi
done

echo "All three services are healthy."
echo ""

for SCENARIO in "${SCENARIOS[@]}"; do

    echo ""
    echo "=========================================="
    echo "Starting scenario: $SCENARIO"
    echo "=========================================="

    LOG_FILE="$RESULT_DIR/${SCENARIO}_workload.log"
    STATS_FILE="$RESULT_DIR/${SCENARIO}_controller_stats.json"
    DECISIONS_FILE="$RESULT_DIR/${SCENARIO}_decisions.json"

    echo "Scenario: $SCENARIO" | tee "$LOG_FILE"
    echo "Started: $(date -u)" | tee -a "$LOG_FILE"

    python workload/generator.py \
        --url http://127.0.0.1:8000 \
        --controller-url http://127.0.0.1:8001 \
        --scenario "$SCENARIO" \
        --duration 60 \
        --base-rate 5 \
        --peak-rate 20 \
        --workers 20 2>&1 | tee -a "$LOG_FILE"

    GENERATOR_STATUS=${PIPESTATUS[0]}

    echo "Finished: $(date -u)" | tee -a "$LOG_FILE"
    echo "Generator exit code: $GENERATOR_STATUS" | tee -a "$LOG_FILE"

    if [ "$GENERATOR_STATUS" -ne 0 ]; then
        echo "WARNING: $SCENARIO failed. Continuing with the next scenario."
    fi

    # Allow the controller to process any final metrics.
    sleep 8

    echo "Collecting controller statistics..."
    curl -fsS http://127.0.0.1:8001/stats \
        -o "$STATS_FILE" || echo "Could not collect stats."

    echo "Collecting controller decisions..."
    curl -fsS "http://127.0.0.1:8001/decisions?limit=100" \
        -o "$DECISIONS_FILE" || echo "Could not collect decisions."

    echo "Saved results for: $SCENARIO"
    echo ""
done

echo "=========================================="
echo "  BATCH EXPERIMENTS COMPLETED"
echo "=========================================="
echo "Results saved in:"
echo "$RESULT_DIR"
echo ""
echo "Files generated:"
find "$RESULT_DIR" -maxdepth 1 -type f -print
echo ""
echo "Keep the files in this folder for project evaluation."
