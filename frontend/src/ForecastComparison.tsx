import { useEffect, useState } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ModelMetric } from './types'

const series = [
  { key: 'observed', label: 'Latest observation', color: '#8696aa' },
  { key: 'actual', label: 'Actual next minute', color: '#45d6bb' },
  { key: 'mlp', label: 'MLP', color: '#ffbb72' },
  { key: 'lstm', label: 'LSTM', color: '#6bbafa' },
  { key: 'cnn', label: 'CNN', color: '#d895ce' },
  { key: 'consensus', label: 'Consensus', color: '#aaa4ff' },
] as const

type SeriesKey = typeof series[number]['key']
type Model = 'mlp' | 'lstm' | 'cnn' | 'consensus'
interface Experiment {
  id: string
  scenario: string
  points: Record<SeriesKey | 'window', number>[]
  metrics: Record<Model, ModelMetric>
}

export function ForecastComparison({ version }: { version: string }) {
  const [runs, setRuns] = useState<Experiment[]>([])
  const [selected, setSelected] = useState('')
  const [failed, setFailed] = useState(false)
  const [visible, setVisible] = useState<SeriesKey[]>(['actual', 'mlp', 'lstm', 'cnn', 'consensus'])
  useEffect(() => {
    const controller = new AbortController()
    const runName = version.replace(/^consensus-/, '')
    fetch('/forecasts-' + encodeURIComponent(runName) + '.json', { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error('Forecast file unavailable')
        const data = await response.json()
        if (data.model_version !== version || !data.experiments?.length) throw new Error('Run mismatch')
        if (!controller.signal.aborted) setRuns(data.experiments)
      })
      .catch(() => { if (!controller.signal.aborted) setFailed(true) })
    return () => controller.abort()
  }, [version])

  const run = runs.find(item => item.id === selected) ?? runs[0]
  return (
    <section className="panel history-panel" id="experiments">
      <div className="panel-heading">
        <div><h2>Forecasts by experiment</h2><p>Each window compares forecasts with the measured average request rate over the following 60 seconds.</p></div>
        <span className="run-tag">{version}</span>
      </div>
      {failed ? <p role="status">The held-out forecasts for this model version are unavailable.</p> : !run ? <p role="status">Loading held-out experiments…</p> : <>
        <label className="experiment-picker">Held-out experiment
          <select value={run.id} onChange={event => setSelected(event.target.value)}>
            {runs.map(item => <option key={item.id} value={item.id}>{item.scenario.replaceAll('_', ' ')} · {item.id.slice(0, 8)}</option>)}
          </select>
        </label>
        <fieldset className="series-picker"><legend>Request rates (req/s)</legend>
          {series.map(({ key, label, color }) => <label key={key}>
            <input type="checkbox" checked={visible.includes(key)} style={{ accentColor: color }}
              onChange={() => setVisible(keys => keys.includes(key) ? keys.filter(k => k !== key) : [...keys, key])}
            />{label}
          </label>)}
        </fieldset>
        {visible.length > 0 ? <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%">
          <LineChart data={run.points} margin={{ top: 8, right: 12, bottom: 18, left: -15 }}>
            <CartesianGrid vertical={false} stroke="#263448" />
            <XAxis dataKey="window" minTickGap={20} label={{ value: 'Forecast window', position: 'insideBottom', offset: -12 }} />
            <YAxis width={50} />
            <Tooltip labelFormatter={value => 'Window ' + value} formatter={(value, name) => [Number(value).toFixed(2) + ' req/s', name]} contentStyle={{ background: '#101927', borderColor: '#384659' }} />
            {series.filter(s => visible.includes(s.key)).map(s => <Line key={s.key} dataKey={s.key} name={s.label}
              stroke={s.color} dot={false} isAnimationActive={false} strokeWidth={2} />)}
          </LineChart>
        </ResponsiveContainer></div> : <p role="status">Select a series to display its request rate.</p>}
        <p className="experiment-caption">{run.points.length} forecast windows · Mean absolute error for this experiment (req/s)</p>
        <div className="experiment-errors">{(['mlp', 'lstm', 'cnn', 'consensus'] as const).map(key =>
          <span key={key}>{key === 'consensus' ? 'Consensus' : key.toUpperCase()} <strong>{run.metrics[key].mae.toFixed(3)}</strong></span>
        )}</div>
      </>}
    </section>
  )
}
