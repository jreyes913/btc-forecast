export interface Candle {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface ForecastPoint {
  time: string;
  mean: number;
  p025: number;
  p16: number;
  p50: number;
  p84: number;
  p975: number;
}

export interface VolatilityPoint {
  time: string;
  total_bps: number;
  idiosyncratic_bps: number;
  typical_bps: number;
}

export interface Metrics {
  alpha_bps: number;
  beta: number;
  capm_r2: number;
  pca_explained_variance_ratio: number;
  pca_loadings: Record<string, number>;
  resid_std_bps: number;
  factor_variance_share: number;
  resid_garch_params: Record<string, number>;
  factor_garch_params: Record<string, number>;
}

export interface Diagnostics {
  n_obs: number;
  last_bar_time: string;
  last_close: number;
  resid_converged: boolean;
  factor_converged: boolean;
  seasonality_active: boolean;
  fit_window_hours: number;
  cone_model: "factor" | "ensemble";
  seasonality_by_series?: Record<string, boolean>;
  history?: { product: string; days: number; bars: number; first: string | null; last: string | null }[];
}

export interface ForecastResponse {
  metrics: Metrics;
  diagnostics: Diagnostics;
  historical_volatility: VolatilityPoint[];
  forecast: ForecastPoint[];
}

export type BacktestSource = "all" | "live" | "replay";

export interface BacktestRow {
  model: string;
  horizon: number;
  n: number;
  cov68: number;
  cov95: number;
  qlike: number;
  mse: number;
  brier: number | null;
  n_strikes: number;
  dm_mean_diff: number | null;
  dm_p_value: number | null;
}

export interface CalibrationBin {
  p_mean: number;
  obs_freq: number;
  n: number;
}

export interface Calibration {
  model: string;
  horizon: number;
  bins: CalibrationBin[];
}

export interface BacktestResponse {
  computed_at: string;
  source: BacktestSource;
  replay_progress: { done: number; total: number };
  rows: BacktestRow[];
  calibration: Calibration[];
  recommended_fit_window: string | null;
  ensemble_weights: EnsembleWeights[];
}

export interface EnsembleWeights {
  variant: "ensemble_bma" | "ensemble_loss";
  source: "live" | "replay";
  horizon: number;
  updates: number;
  weights: Record<"factor" | "gjr" | "ewma", number>;
}

export interface LiveBar {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface LiveResponse {
  bar: LiveBar | null;
  last_closed_time: string | null;
  cone_origin_time: string | null;
  cone_origin_price: number | null;
}

/** Thrown on HTTP 503: the backend is up but still loading data or fitting. */
export class NotReadyError extends Error {}

export async function getJson<T>(url: string, signal: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal });
  if (res.status === 503) {
    const body = await res.json().catch(() => ({}));
    throw new NotReadyError(body.detail ?? "Backend not ready");
  }
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json() as Promise<T>;
}

export interface LadderRow {
  strike: number;
  p_above: number;
  p_below: number;
  beyond_grid: "low" | "high" | null;
  max_yes_cents: number | null;
  max_no_cents: number | null;
  bands: string[];
  is_current: boolean;
  kalshi_yes_ask?: number | null;
  kalshi_no_ask?: number | null;
  edge_yes?: number | null;
  edge_no?: number | null;
  signal?: "yes" | "no" | null;
}

export interface KalshiStatus {
  status: "off" | "pending" | "ok" | "stale" | "no_market" | "error";
  event_ticker?: string | null;
  fetched_at?: string | null;
  age_seconds?: number | null;
  message?: string | null;
  matched_strikes?: number;
}

export interface LadderResponse {
  available: boolean;
  deadline: string;
  which: "next" | "following";
  minutes_left: number;
  reference_price: number;
  reference_is_live: boolean;
  cone_origin_time: string;
  cone_model: string;
  edge_points: number;
  horizon_minutes: number | null;
  ranges: { p68: [number, number]; p95: [number, number]; median: number } | null;
  rows: LadderRow[];
  kalshi?: KalshiStatus;
}
