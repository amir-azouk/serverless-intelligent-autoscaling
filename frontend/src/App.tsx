import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import './App.css'
import { ForecastComparison } from './ForecastComparison'
import { getControllerHealth, getControllerStats, getDecisions, getModelReport } from './api'
import type { ControllerStats, ModelReport, ScalingDecision } from './types'

const MODEL_NAMES: Record<string, string> = {
  mlp: 'MLP',
  lstm: 'LSTM',
  cnn: 'CNN',
  consensus: 'Consensus',
}

function number(value: number | null | undefined, digits = 2) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}

function time(value: string | null | undefined) {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime())
    ? '—'
    : date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

function titleCase(value: string | null | undefined) {
  return value ? value.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase()) : '—'
}

function MetricCard({ label, value, note, accent }: {
  label: string
  value: string
  note: string
  accent: 'blue' | 'mint' | 'amber' | 'violet'
}) {
  return (
    <article className={`metric-card accent-${accent}`}>
      <div className="metric-card-top">
        <span>{label}</span>
        <span className="metric-spark" aria-hidden="true" />
      </div>
      <strong>{value}</strong>
      <small>{note}</small>
    </article>
  )
}

function DecisionChart({ decisions }: { decisions: ScalingDecision[] }) {
  const data = useMemo(
    () => decisions.slice(-36).map((decision, index) => ({
      index: index + 1,
      time: time(decision.timestamp),
      observed: decision.observed_request_rate,
      predicted: decision.predicted_request_rate,
    })),
    [decisions],
  )

  if (data.length === 0) {
    return (
      <div className="empty-chart">
        <div className="empty-chart-icon">↗</div>
        <strong>Waiting for controller decisions</strong>
        <span>When metrics reach the controller, observed and predicted request rates will appear here.</span>
      </div>
    )
  }

  return (
    <div className="chart-wrap">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 14, left: -12, bottom: 0 }}>
          <CartesianGrid stroke="#202b3b" strokeDasharray="3 5" vertical={false} />
          <XAxis dataKey="time" tickLine={false} axisLine={false} minTickGap={26} />
          <YAxis tickLine={false} axisLine={false} width={48} tickFormatter={(value: number) => `${value}`} />
          <Tooltip
            contentStyle={{ background: '#111a29', border: '1px solid #2b3749', borderRadius: 12 }}
            labelStyle={{ color: '#aab6c8' }}
            formatter={(value) => [`${number(Number(value))} req/s`, undefined]}
          />
          <Legend verticalAlign="top" align="right" height={36} iconType="circle" />
          <Line name="Observed" type="monotone" dataKey="observed" stroke="#45d6bb" strokeWidth={2.5} dot={false} activeDot={{ r: 4 }} />
          <Line name="Predicted" type="monotone" dataKey="predicted" stroke="#8797ff" strokeWidth={2.5} dot={false} activeDot={{ r: 4 }} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function LatestDecision({ decision }: { decision?: ScalingDecision }) {
  if (!decision) {
    return (
      <div className="latest-empty">
        <span className="pulse-ring" />
        <div>
          <strong>No decisions yet</strong>
          <p>Start a workload experiment and the controller’s latest recommendation will show here.</p>
        </div>
      </div>
    )
  }

  const action = decision.scaling_recommendation
  const actionClass = action === 'scale_up' ? 'up' : action === 'scale_down' ? 'down' : 'hold'

  return (
    <div className="latest-decision">
      <div className="decision-title-row">
        <span className={`action-pill ${actionClass}`}><i />{titleCase(action)}</span>
        <span className="strategy-label">{titleCase(decision.strategy)}</span>
      </div>
      <p className="decision-reason">{decision.reason}</p>
      <div className="decision-rate-row">
        <div><span>Observed</span><strong>{number(decision.observed_request_rate)} <small>req/s</small></strong></div>
        <div><span>Forecast</span><strong>{number(decision.predicted_request_rate)} <small>req/s</small></strong></div>
      </div>
      <div className="instance-change">
        <div>
          <span>Minimum instances</span>
          <strong>{decision.current_config.min_instances}<b>→</b>{decision.target_config.min_instances}</strong>
        </div>
        <span className={`apply-state ${decision.apply.status === 'succeeded' ? 'success' : ''}`}>
          {titleCase(decision.apply.status)}
        </span>
      </div>
      {decision.blocked_by.length > 0 && (
        <div className="guard-row">
          <span>Guardrails</span>
          {decision.blocked_by.map((guard) => <span className="guard-chip" key={guard}>{titleCase(guard)}</span>)}
        </div>
      )}
      {decision.estimated_hourly_cost_usd != null && <p className="experiment-caption">
        Estimated cost · US${number(decision.estimated_hourly_cost_usd, 4)}/hour
      </p>}
      <div className="decision-footnote">
        <span>{decision.experiment_id ? `Experiment ${decision.experiment_id.slice(0, 8)}` : decision.service}</span>
        <time>{time(decision.timestamp)}</time>
      </div>
    </div>
  )
}

function ModelPerformance({ report }: { report: ModelReport | null }) {
  if (!report) {
    return <div className="report-loading">Loading the saved model evaluation…</div>
  }

  const modelKeys = ['mlp', 'lstm', 'cnn', 'consensus'] as const
  const maeData = modelKeys.map((key) => ({ model: MODEL_NAMES[key], mae: report.test_metrics[key]?.mae }))

  return (
    <>
      <div className="model-chart">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={maeData} margin={{ top: 8, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid stroke="#202b3b" strokeDasharray="3 5" vertical={false} />
            <XAxis dataKey="model" tickLine={false} axisLine={false} />
            <YAxis tickLine={false} axisLine={false} />
            <Tooltip
              contentStyle={{ background: '#111a29', border: '1px solid #2b3749', borderRadius: 12 }}
              cursor={{ fill: 'rgba(135,151,255,.08)' }}
              formatter={(value) => [`${number(Number(value), 3)} req/s`, 'Test MAE']}
            />
            <Bar dataKey="mae" name="Test MAE" fill="#8797ff" radius={[5, 5, 0, 0]} maxBarSize={42} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="model-table-wrap">
        <table className="model-table">
          <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>Inference (ms)</th></tr></thead>
          <tbody>
            {modelKeys.map((key) => {
              const metrics = report.test_metrics[key]
              return (
                <tr key={key}>
                  <td>{MODEL_NAMES[key]}{key === 'consensus' && <span className="table-tag">ensemble</span>}</td>
                  <td>{number(metrics?.mae, 3)}</td>
                  <td>{number(metrics?.rmse, 3)}</td>
                  <td title={`MAPE includes ${metrics?.mape_sample_count} of ${metrics?.sample_count} windows`}>{metrics?.mape_percent == null ? '—' : `${number(metrics.mape_percent)}%`}</td>
                  <td>{number(report.inference_ms_batch_size_1?.[key], 3)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <div className="model-report-foot">
        <span>Held-out test set · {report.test_metrics.consensus?.sample_count ?? '—'} windows</span>
        <span>{report.prediction_horizon_seconds} s forecast · CPU timing for one window</span>
      </div>
    </>
  )
}

function ExpertWeights({ report }: { report: ModelReport | null }) {
  if (!report) return <div className="report-loading">Waiting for model report…</div>
  const weights = report.expert_weights

  return (
    <div className="weight-list">
      {(['mlp', 'lstm', 'cnn'] as const).map((key) => (
        <div className="weight-item" key={key}>
          <div className="weight-heading"><span>{MODEL_NAMES[key]}</span><strong>{number(weights[key] * 100, 1)}%</strong></div>
          <div className="weight-track"><span className={`weight-fill weight-${key}`} style={{ width: `${Math.max(0, Math.min(100, weights[key] * 100))}%` }} /></div>
          <small>Validation MAE: {number(report.validation_metrics[key]?.mae)} req/s</small>
        </div>
      ))}
      <div className="weight-note"><span className="note-icon">i</span><span>Consensus weights were calculated from validation MAE. Final scores use the separate held-out test experiments.</span></div>
    </div>
  )
}

function App() {
  const [stats, setStats] = useState<ControllerStats | null>(null)
  const [decisions, setDecisions] = useState<ScalingDecision[]>([])
  const [report, setReport] = useState<ModelReport | null>(null)
  const [connection, setConnection] = useState<'connecting' | 'online' | 'offline'>('connecting')
  const [reportFailed, setReportFailed] = useState(false)
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  const [expandedHistory, setExpandedHistory] = useState(false)
  const [section, setSection] = useState(() => window.location.hash || '#overview')
  useEffect(() => {
    const update = () => setSection(window.location.hash || '#overview')
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])
  const inFlight = useRef(false)
  const refresh = useCallback(async () => {
    if (inFlight.current) return
    inFlight.current = true
    setRefreshing(true)
    try {
      const [health, nextStats, nextDecisions] = await Promise.all([
        getControllerHealth(),
        getControllerStats(),
        getDecisions(),
      ])
      if (health.status !== 'ok') throw new Error('Controller unavailable')
      setStats(nextStats)
      setDecisions(nextDecisions)
      setConnection('online')
      setLastUpdated(new Date())
    } catch {
      setConnection('offline')
    } finally {
      inFlight.current = false
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    const initial = window.setTimeout(refresh, 0)
    const timer = window.setInterval(() => void refresh(), 5000)
    return () => {
      window.clearTimeout(initial)
      window.clearInterval(timer)
    }
  }, [refresh])

  useEffect(() => {
    getModelReport().then(setReport).catch(() => setReportFailed(true))
  }, [])

  const orderedDecisions = useMemo(
    () => [...decisions].sort((a, b) => Date.parse(a.timestamp) - Date.parse(b.timestamp)),
    [decisions],
  )
  const latestDecision = orderedDecisions.at(-1)
  const currentInstances = stats?.current_config.min_instances
  const offline = connection === 'offline'
  const modeNote = offline ? 'Last known mode' : stats?.dry_run ? 'Changes simulated · dry run' : 'Live controller mode'
  const showReportFirst = offline || !latestDecision
  const evaluation = reportFailed ? (
    <section id="models" className="connection-message" role="status">The saved model report could not be loaded. Reload the page to retry.</section>
  ) : (
    <section className="model-grid" id="models">
      <article className="panel model-panel">
        <div className="panel-heading">
          <div><div className="eyebrow small">HELD-OUT EVALUATION</div><h2>Model performance</h2><p>Mean absolute error (req/s) · lower is better</p></div>
          {report && <span className="run-tag">{report.model_version}</span>}
        </div>
        <ModelPerformance report={report} />
      </article>
      <article className="panel weights-panel">
        <div className="panel-heading">
          <div><div className="eyebrow small">SAVED MODEL</div><h2>Consensus weights</h2><p>Based on validation error</p></div>
          {report && <span className="weights-total">Σ {number(Object.values(report.expert_weights).reduce((sum, value) => sum + value, 0))}</span>}
        </div>
        <ExpertWeights report={report} />
      </article>
    </section>
  )

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="Autoscaling dashboard home">
          <span className="brand-mark"><span>↗</span></span>
          <span className="brand-name">serverless<span>autoscaling</span></span>
        </a>
        <div className="side-caption">WORKSPACE</div>
        {[
          ['#overview', '▦', 'Overview'], ['#traffic', '⌁', 'Traffic & forecasts'],
          ['#models', '◌', 'Model evaluation'], ['#experiments', '∿', 'Experiments'],
          ['#decisions', '☷', 'Decision history'],
        ].map(([href, icon, label]) => (
          <a key={href} className={section === href ? 'nav-link active' : 'nav-link'} href={href}
             title={label} aria-label={label} aria-current={section === href ? 'location' : undefined}>
            <span className="nav-icon" aria-hidden="true">{icon}</span>{label}
          </a>
        ))}
        <div className="sidebar-spacer" />
        <div className="sidebar-service">
          <span className={`connection-dot ${connection}`} />
          <div><strong>Controller</strong><small>{connection === 'online' ? 'Connected' : connection === 'connecting' ? 'Connecting…' : 'Not reachable'}</small></div>
        </div>
        <div className="sidebar-note">Predictive autoscaling<br />Local experiment dashboard</div>
      </aside>

      <main className="main-area" id="overview">
        <header className="topbar">
          <div className="breadcrumbs"><span>Monitoring</span><b>/</b><strong>Overview</strong></div>
          <div className="topbar-actions">
            <span className={`connection-pill ${connection}`}><i />{connection === 'online' ? 'Controller online' : connection === 'connecting' ? 'Connecting' : 'Controller offline'}</span>
            <button className="refresh-button" onClick={() => void refresh()} disabled={refreshing} title="Refresh controller data">
              <span className={refreshing ? 'refresh-symbol spinning' : 'refresh-symbol'}>↻</span> Refresh
            </button>
          </div>
        </header>

        <section className="page-intro">
          <div>
            <div className="eyebrow"><span className="eyebrow-line" />SYSTEM MONITOR</div>
            <h1>Autoscaling overview</h1>
            <p>See workload demand, model forecasts and scaling decisions in one place.</p>
          </div>
          {lastUpdated && <div className="updated-stamp"><span>LAST UPDATE</span><strong>{time(lastUpdated.toISOString())}</strong></div>}
        </section>

        {offline && (
          <div className="connection-message" role="status">
            <span className="message-mark">!</span>
            <div><strong>Live updates paused</strong><span>{lastUpdated && 'Controller values are from the last update. '}Retrying the connection every 5 seconds.</span></div>
          </div>
        )}

        {stats && <section className="metrics-grid" aria-label="Controller summary">
          <MetricCard label="Controller strategy" value={titleCase(stats?.strategy)} note={modeNote} accent="blue" />
          <MetricCard label="Decisions made" value={stats ? String(stats.decisions) : '—'} note={`${stats?.direction_reversals ?? 0} direction reversals`} accent="mint" />
          <MetricCard label="Metrics received" value={stats ? stats.metrics_rows_received.toLocaleString() : '—'} note={`${stats?.metrics_rows_ignored ?? 0} rows ignored`} accent="amber" />
          <MetricCard label="Minimum instances" value={currentInstances === undefined ? '—' : String(currentInstances)} note={`Prediction window ${stats?.prediction_window ?? '—'}`} accent="violet" />
        </section>}

        {showReportFirst && evaluation}
        <section className="primary-grid" id="traffic">
          <article className="panel traffic-panel">
            <div className="panel-heading">
              <div><div className="eyebrow small">WORKLOAD</div><h2>Observed vs predicted rate</h2><p>Controller decisions · latest {Math.min(36, orderedDecisions.length)} points</p></div>
              <span className="horizon-tag">60 sec forecast horizon</span>
            </div>
            <DecisionChart decisions={orderedDecisions} />
            <div className="chart-foot"><span><i className="legend-dot observed" />Observed requests/sec</span><span><i className="legend-dot predicted" />Consensus forecast</span><span className="poll-note">Auto refresh · 5 sec</span></div>
          </article>

          <article className="panel latest-panel">
            <div className="panel-heading compact"><div><div className="eyebrow small">CONTROLLER OUTPUT</div><h2>Latest decision</h2></div></div>
            <LatestDecision decision={latestDecision} />
          </article>
        </section>

        {!showReportFirst && evaluation}

        {report ? <ForecastComparison key={report.model_version} version={report.model_version} />
          : <section id="experiments" className="panel history-panel"><h2>Forecasts by experiment</h2>
            <p role="status">{reportFailed ? 'The model report is unavailable.' : 'Loading the model report…'}</p></section>}

        <section className="panel history-panel" id="decisions">
          <div className="panel-heading history-heading">
            <div><div className="eyebrow small">RECENT ACTIVITY</div><h2>Decision history</h2><p>Most recent controller recommendations</p></div>
            <span className="count-tag">{orderedDecisions.length} loaded</span>
          </div>
          {orderedDecisions.length === 0 ? (
            <div className="history-empty">No decisions received yet. This table will populate as the controller evaluates workload metrics.</div>
          ) : (
            <div className="table-scroll">
              <table className="history-table">
                <thead><tr><th>TIME</th><th>STRATEGY</th><th>OBSERVED</th><th>FORECAST</th><th>RECOMMENDATION</th><th>MIN INSTANCES</th><th>GUARDS</th></tr></thead>
                <tbody>
                  {[...orderedDecisions].reverse().slice(0, expandedHistory ? undefined : 8).map((decision) => (
                    <tr key={decision.decision_id}>
                      <td className="time-cell">{time(decision.timestamp)}</td>
                      <td><span className={`strategy-chip ${decision.strategy}`}>{titleCase(decision.strategy)}</span></td>
                      <td>{number(decision.observed_request_rate)} <small>req/s</small></td>
                      <td>{number(decision.predicted_request_rate)} <small>req/s</small></td>
                      <td><span className={`recommendation ${decision.scaling_recommendation}`}>{titleCase(decision.scaling_recommendation)}</span></td>
                      <td>{decision.current_config.min_instances}<b className="table-arrow">→</b>{decision.target_config.min_instances}</td>
                      <td>{decision.blocked_by.length ? decision.blocked_by.map(titleCase).join(', ') : <span className="muted">None</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="history-footer"><span>Showing {expandedHistory ? orderedDecisions.length : Math.min(8, orderedDecisions.length)} of {orderedDecisions.length} recent decisions</span>{orderedDecisions.length > 8 && <button className="refresh-button" aria-expanded={expandedHistory} onClick={() => setExpandedHistory(!expandedHistory)}>{expandedHistory ? 'Show latest 8' : 'Show all loaded decisions'}</button>}<span>Source: controller API · <code>GET /decisions</code></span></div>
        </section>

        <footer className="app-footer"><span>Intelligent Serverless Autoscaling</span><span>Forecasts are advisory; controller guardrails remain active.</span></footer>
      </main>
    </div>
  )
}

export default App
