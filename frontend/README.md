# Autoscaling dashboard

React and Vite dashboard for the controller and trained forecasting models.

## Start locally

With Node.js installed, run the following from the repository root. The install
step uses the project's pnpm lockfile and is only needed on first setup or when
dependencies change.

```bash
cd frontend
npx pnpm@11.25.0 install --frozen-lockfile
npm run dev
```

Open the local address printed by Vite (normally `http://127.0.0.1:5173`). The Vite development server proxies `/controller/*` requests to `http://127.0.0.1:8001`, so the browser can read the controller without changing its CORS settings. Set `VITE_CONTROLLER_URL` if the controller is running elsewhere.

The dashboard refreshes controller health, stats, and decisions every five seconds. The saved evaluation is available even when the controller is offline. It comes from `ml/artifacts/run-002/report.json`. To use a different training run, set `MODEL_RUN` to its folder name when starting or building the dashboard, for example `MODEL_RUN=run-003 npm run dev`.

The report summary is generated into `public/model-report.json` before development and production builds. That generated copy is ignored by Git; the report in `ml/artifacts/<run>/report.json` remains the source of truth.

## Connect to local services

To see controller status, start the prediction API and the controller in separate
terminals from the repository root with the ML environment installed. The local
dry run uses [the repeat Docker benchmark](../results/capacity/capacity_local-docker-arm64-repeat_20261216T152947Z.csv),
which sustained 10 requests per second. Use a separate capacity measurement
for a different deployment.

```bash
MODEL_DIR=ml/artifacts/run-002 .venv-ml/bin/python -m uvicorn ml.api:app --host 127.0.0.1 --port 8003
```

```bash
DRY_RUN=true STRATEGY=predictive CAPACITY_PER_INSTANCE_RPS=10 \
  PREDICTION_URL=http://127.0.0.1:8003/api/v1/predictions \
  .venv-ml/bin/python -m uvicorn controller.service:app --host 127.0.0.1 --port 8001
```

The controller needs 12 recent five-second observations from one experiment
before it requests the first prediction. Until then the dashboard shows the
saved evaluation above the empty traffic chart. Once decisions arrive, the chart
shows the observed rate and the forecast for the following 60 seconds at the
time the controller made each decision.

## Build

```bash
npm run build
```

The production host must proxy `/controller/*` requests to the controller service. The dashboard only displays controller decisions; it does not issue scaling changes.

## Held-out forecast comparison

Open **Experiments** and select a held-out run. Each point compares all three
experts and their consensus with the actual mean request rate over the same
future 60 seconds. Select **Latest observation** to see the last input rate at
each forecast window. The live traffic chart uses the controller's decision
time and displays its recorded consensus. The evaluation table includes CPU
inference time in milliseconds for one window.

The dashboard ships the verified run-002 forecast series. To regenerate it,
run this command from the repository root with the ML dependencies installed.

```bash
PYTHONPATH=. .venv-ml/bin/python frontend/scripts/export_forecasts.py --model-dir ml/artifacts/run-002
```

The exporter evaluates the saved test experiment IDs and checks aggregate
errors and window counts against the training report before writing the file.
For another model run, export that run and set MODEL_RUN for the dashboard.
