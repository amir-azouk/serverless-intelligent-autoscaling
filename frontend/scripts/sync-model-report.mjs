import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const frontendRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const repositoryRoot = resolve(frontendRoot, '..')
const runName = process.env.MODEL_RUN || 'run-002'
const sourcePath = resolve(repositoryRoot, 'ml', 'artifacts', runName, 'report.json')
const report = JSON.parse(await readFile(sourcePath, 'utf8'))

if (!report.expert_weights || !report.validation_metrics || !report.test_metrics) {
  throw new Error(`Training report is missing model metrics: ${sourcePath}`)
}

const dashboardReport = {
  model_version: `consensus-${runName}`,
  prediction_horizon_seconds: report.prediction_horizon_seconds,
  expert_weights: report.expert_weights,
  validation_metrics: report.validation_metrics,
  test_metrics: report.test_metrics,
  inference_ms_batch_size_1: report.inference_ms_batch_size_1,
}

const publicDirectory = resolve(frontendRoot, 'public')
await mkdir(publicDirectory, { recursive: true })
await writeFile(
  resolve(publicDirectory, 'model-report.json'),
  `${JSON.stringify(dashboardReport, null, 2)}\n`,
  'utf8',
)

console.log(`Dashboard model summary synced from ${sourcePath}`)
