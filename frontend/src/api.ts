import type { ControllerHealth, ControllerStats, ModelReport, ScalingDecision } from './types'

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url, { signal: AbortSignal.timeout(8000), headers: { Accept: 'application/json' } })
  if (!response.ok) {
    throw new Error(`${url} returned ${response.status} ${response.statusText}`)
  }
  return response.json() as Promise<T>
}

export function getControllerHealth() {
  return getJson<ControllerHealth>('/controller/health')
}

export function getControllerStats() {
  return getJson<ControllerStats>('/controller/stats')
}

export function getDecisions() {
  return getJson<ScalingDecision[]>('/controller/decisions?limit=100')
}

export function getModelReport() {
  return getJson<ModelReport>('/model-report.json')
}
