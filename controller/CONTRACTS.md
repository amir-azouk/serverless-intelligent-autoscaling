# Controller data contracts (v1.0)

Owner: Member 3. Agreed with: Member 1, Amir (metrics), Member 2, Endri (predictions), frontend.
Source of truth: `controller/contracts.py`. JSON Schemas in `controller/schemas/*.schema.json`
are generated from it with `python -m controller.export_schemas` (run from the repo root).
Example payloads for mocking: `controller/examples/`. Tests: `tests/test_controller_contracts.py`.

## 1. Prediction API (controller ↔ Endri's prediction service)

**Endpoint (agreed with Endri):** `POST /api/v1/predictions` on the **separate prediction service**,
local URL `http://127.0.0.1:8003/api/v1/predictions`; deployed URL to be added. The controller reads it from
the `PREDICTION_URL` environment variable.

**Request** (`PredictionRequest`, controller → API), sent every 5 s:

```json
{
  "schema_version": "1.0",
  "service": "intelligent-autoscaling-api",
  "observations": [ <12 metrics rows, oldest first, same format as section 2> ]
}
```
Rules enforced by the controller: all rows have the same `source` and the same `interval_seconds`,
and timestamps strictly increase. Only `simulated_workload` rows with `interval_seconds = 5` go into
the window. 60 s Cloud Monitoring rows are **never** mixed in, as Endri asked. The controller does
not call the API until it has 12 rows.

**Response** (`PredictionInput`, API → controller):

| Field | Type | Required | Meaning |
|---|---|---|---|
| `timestamp` | ISO 8601 UTC | yes | When the forecast was made |
| `prediction_horizon_seconds` | int, 1–3600 | yes | 60 |
| `mlp_prediction`, `lstm_prediction`, `cnn_prediction` | float ≥ 0 | yes | Per-expert forecasts, same unit as consensus |
| `consensus_prediction` | float ≥ 0 | yes | **Average request rate in requests/second over the next 60 s, i.e. the mean of the next 12 five-second intervals. Not a total count.** 85.5 means "85.5 requests per second on average", about 5,130 requests in the minute. |
| `unit` | `"requests_per_second"` | no (default) | |
| `service` | string | no | |
| `model_version` | string | no | e.g. `consensus-v1`. The local mock sends `mock-naive` / `mock-oracle`, so mock runs are never reported as ML results |
| `expert_weights` | `{name: weight}` | no | Logged for traceability to the paper |
| `schema_version` | string | no (default `"1.0"`) | |

Unknown fields are rejected, so a typo fails in tests. A response older than 15 s is ignored.

## 2. Metrics snapshot (Amir's workload generator / Cloud Monitoring → controller)

Field names (unchanged): `timestamp`, `request_count`, `request_rate` (requests/second),
`avg_latency_ms`, `p95_latency_ms`, `error_rate` (0–1), `cpu_utilisation` (**fraction 0–1**),
`memory_utilisation` (**fraction 0–1**), `active_instances`.

Additions (agreed 14 Dec; the controller accepts all 17 fields of `workload_metrics_v4.csv`):

| Field | Type | Required | Notes |
|---|---|---|---|
| `source` | `simulated_workload` / `cloud_monitoring` | yes | The two are never mixed |
| `interval_seconds` | float > 0 | yes | Measured window, e.g. 5.01. Rows within ±0.5 s of 5 s count as 5 s rows |
| `experiment_id` | string | no | Groups one run, e.g. `exp-2026-12-14-spike-predictive`. Copied onto decisions |
| `scenario` | string | no | e.g. `spike`, `bursty` |
| `service` | string | no | |
| `idle_instances` | int | no | Cloud Run only |
| `observed_request_span_seconds` | float ≥ 0 | no | From Amir's v4 rows: time between first and last request in the window |
| `observed_request_rate` | float ≥ 0 | no | v4: `request_count` / observed span; null if span is 0 |
| `first_request_at`, `last_request_at` | UTC timestamp | no | v4: first/last request in the window |

How the controller treats special rows:
- **Zero-request windows** (`request_count = 0`, `request_rate = 0.0`, first/last request and
  observed span/rate `null`, latencies `null` or `0.0`): accepted and used. They keep the 12-row
  prediction window continuous, and the threshold baseline sees them as 0 % utilisation.
- **`request_rate = null`** (Amir's monitoring reports this when an experiment didn't overlap the
  window): stored and counted in `/stats`, but never used for a decision or the prediction window.
- **Several experiments at once:** set `EXPERIMENT_ID` on the controller to use only that
  experiment's rows. Others are ignored and counted.

Rules enforced by the controller (rejected with HTTP 422 otherwise):
- `timestamp` must be **UTC with an explicit offset** (`Z` or `+00:00`). Naive or non-UTC times are rejected.
- CPU/memory must be fractions. A percent value like `23.7` is rejected, not silently misread.
  (Amir: `psutil` returns percent, so divide by 100.)
- Unavailable values are `null`, never estimated.

**Where the 5 s model input comes from:** the workload generator aggregates the 5 s observations
centrally (`source = simulated_workload`), so it stays correct when Cloud Run runs several
instances. Cloud Monitoring (`source = cloud_monitoring`, typically 60 s) is used for evaluation only
and never enters the model's 5 s input window.

## 3. Scaling decision (controller → frontend + evaluation log)

Keeps the five fields from the original proposal (`timestamp`, `predicted_request_rate`,
`scaling_recommendation`, `reason`, `minimum_instances_target`) and adds:

| Field | Why |
|---|---|
| `decision_id`, `strategy` (`predictive` / `threshold`) | Compare the two strategies from the same log |
| `current_config`, `target_config` (`min_instances`, `max_instances`, `max_concurrency`) | Shows exactly which supported Cloud Run settings would change |
| `required_instances` | Raw capacity estimate before rounding and guards |
| `recommended_min_instances` | What the policy asked for before guards (added in step 3); `minimum_instances_target` is what remains after them |
| `blocked_by` (`cooldown`, `anti_flapping`, `cost_cap`, `max_instances`, `stale_input`, `dry_run`) | Explains why a recommendation was not applied |
| `observed_request_rate`, `metrics_source` | Links the decision to the evidence it used |
| `estimated_hourly_cost_usd` | Cost-aware comparison |
| `apply.status` (`not_attempted` / `pending` / `succeeded` / `failed`), `operation_name`, `confirmed_at`, `error` | `succeeded` is only allowed with an API confirmation time |

Rules enforced in code:
- `minimum_instances_target` must equal `target_config.min_instances`.
- Predictive decisions must record `predicted_request_rate`.
- `min_instances ≤ max_instances`.
- Nothing may be applied if the target equals the current config.

## Agreed decisions (updated 14 Dec 2026)
- **Metrics:** as in section 2 (float `interval_seconds`, fractions for CPU/memory, `experiment_id`,
  `scenario`, UTC, nulls for missing values, simulated and Cloud Monitoring data kept separate).
- **Prediction:** published every 5 s from the latest 12 five-second observations, predicting the
  average requests/second over the next 60 s. MLP/LSTM/CNN and consensus outputs, `model_version`
  included; mocks are labelled `mock-naive` / `mock-oracle`.
- **Prediction API runs as a separate service**, not inside the backend.
- **Autoscaling:** predictive and threshold policies both kept, with the same measured capacity,
  target utilisation and Cloud Run configuration. Cooldown, anti-flapping, cost cap and dry run kept.
  A scaling change is only reported as successful after Cloud Run API confirmation.
- **Capacity/concurrency:** benchmark Cloud Run max concurrency **80, 10, 5 and 2** (throughput,
  p95 latency, failures) with `infrastructure/scripts/measure_capacity.py --concurrency N`, then pick
  one setting and keep it identical for both strategies.
- **Ports (local):** backend **8000**, controller **8001**, mock prediction service **8002**,
  real prediction service **8003** (`PREDICTION_URL=http://127.0.0.1:8003/api/v1/predictions`).
  Inside containers everything listens on `$PORT` = 8080, as Cloud Run requires.
- **Dashboard:** polls `GET /decisions/latest`; history from `GET /decisions` and the JSON-lines log.
- **Cloud:** Cloud Run, `europe-west2`, backend service `intelligent-autoscaling-api`. GCP project,
  billing and budget agreed before any resource is created.
- **Git:** feature branches and pull requests into `main`.
- **Python:** 3.13 for Docker images and deployment; newer local versions are fine if compatible.

## Open items
1. **Amir:** update `monitoring.py` to emit fractions (percent / 100) and add `experiment_id` /
   `scenario`; generator-side 5 s aggregation.
2. **Endri:** separate prediction service on port 8003 implementing section 1.
3. **Amir:** who sends the rows to the controller's `POST /metrics`? Suggestion: after
   `save_metrics`, the backend (or the generator) also POSTs each row to `CONTROLLER_URL`
   (`http://127.0.0.1:8001/metrics`) when that variable is set.
4. **Group:** GCP project, billing account and budget figure (the cost cap currently assumes
   $10 over 100 experiment hours as a placeholder).
