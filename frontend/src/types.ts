export interface ControllerHealth {
  status: string
  strategy?: string
  dry_run?: boolean
}

export interface ServiceConfig {
  min_instances: number
  max_instances: number
  max_concurrency: number
}

export interface ScalingDecision {
  schema_version: string
  timestamp: string
  predicted_request_rate: number | null
  scaling_recommendation: 'scale_up' | 'scale_down' | 'hold'
  reason: string
  minimum_instances_target: number
  decision_id: string
  strategy: 'predictive' | 'threshold'
  service: string
  experiment_id: string | null
  observed_request_rate: number | null
  current_config: ServiceConfig
  target_config: ServiceConfig
  blocked_by: string[]
  estimated_hourly_cost_usd: number | null
  apply: {
    status: 'not_attempted' | 'pending' | 'succeeded' | 'failed'
    operation_name: string | null
    confirmed_at: string | null
    error: string | null
  }
}

export interface ControllerStats {
  strategy: string
  dry_run: boolean
  decisions: number
  prediction_window: string
  metrics_rows_received: number
  metrics_rows_ignored: number
  config_changes: number
  direction_reversals: number
  current_config: ServiceConfig
}

export interface ModelMetric {
  mae: number
  rmse: number
  mape_percent: number | null
  sample_count: number
  mape_sample_count: number
}

export interface ModelReport {
  inference_ms_batch_size_1?: Record<'mlp' | 'lstm' | 'cnn' | 'consensus', number>
  model_version: string
  prediction_horizon_seconds: number
  expert_weights: Record<'mlp' | 'lstm' | 'cnn', number>
  validation_metrics: Record<'mlp' | 'lstm' | 'cnn', ModelMetric>
  test_metrics: Record<'mlp' | 'lstm' | 'cnn' | 'consensus', ModelMetric>
}
