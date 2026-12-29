import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts'
import { RefreshCw, TrendingUp, AlertTriangle, ShieldAlert } from 'lucide-react'
import api from '../services/api'

const HORIZONS = [
  { days: 7, label: '7 Days' },
  { days: 10, label: '10 Days' },
  { days: 15, label: '15 Days' },
]

function ForecastTooltip({ active, payload, symbol }) {
  if (!active || !payload || !payload.length) return null
  const pt = payload[0]?.payload
  if (!pt) return null

  const isPredicted = pt.pointType === 'ML Predicted Price'
  const price = isPredicted ? pt.predictedPrice : pt.actualPrice

  return (
    <div
      className="rounded-xl border p-3 text-xs shadow-xl"
      style={{
        backgroundColor: 'var(--tooltip-bg)',
        borderColor: 'var(--tooltip-border)',
        color: 'var(--tooltip-text)',
      }}
    >
      <p className="font-semibold mb-1">{pt.date} · {symbol}</p>
      <p className="mb-1">
        <span className="opacity-70">Status: </span>
        <span className={isPredicted ? 'text-emerald-400 font-semibold' : 'text-cyan-400 font-semibold'}>
          {isPredicted ? 'Predicted (ML Predicted Price)' : 'Actual Price'}
        </span>
      </p>
      <p>
        <span className="opacity-70">Price: </span>
        <span className="font-semibold">{price != null ? Number(price).toFixed(2) : '—'}</span>
      </p>
      {isPredicted && pt.expectedChangePercent != null && (
        <p className={pt.expectedChangePercent >= 0 ? 'text-emerald-400 mt-0.5' : 'text-red-400 mt-0.5'}>
          Expected Change: {pt.expectedChangePercent >= 0 ? '+' : ''}{Number(pt.expectedChangePercent).toFixed(2)}%
        </p>
      )}
    </div>
  )
}

export default function DynamicPriceForecast({ symbol, period = '2y' }) {
  const [horizon, setHorizon] = useState(7)
  const [forecast, setForecast] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [selectedPoint, setSelectedPoint] = useState(null)

  const effectivePeriod = period === '1mo' || period === '3mo' || period === '6mo' ? '2y' : period

  const fetchForecast = useCallback(async () => {
    if (!symbol) return
    try {
      setLoading(true)
      setError('')
      const res = await api.get(`/stocks/${encodeURIComponent(symbol)}/ml-price-forecast`, {
        params: { horizon, period: effectivePeriod },
      })
      setForecast(res.data)
      setSelectedPoint(null)
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Unable to generate ML stock price forecast.')
      setForecast(null)
    } finally {
      setLoading(false)
    }
  }, [symbol, horizon, effectivePeriod])

  useEffect(() => {
    let active = true
    if (!symbol) return
    api
      .get(`/stocks/${encodeURIComponent(symbol)}/ml-price-forecast`, {
        params: { horizon, period: effectivePeriod },
      })
      .then((res) => {
        if (active) {
          setForecast(res.data)
          setError('')
          setSelectedPoint(null)
        }
      })
      .catch((err) => {
        if (active) {
          setError(err.response?.data?.detail || err.message || 'Unable to generate ML stock price forecast.')
          setForecast(null)
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [symbol, horizon, effectivePeriod])

  const { chartData, boundaryDate } = useMemo(() => {
    if (!forecast) return { chartData: [], boundaryDate: null }
    const hist = Array.isArray(forecast.historical_data) ? forecast.historical_data : []
    const pred = Array.isArray(forecast.forecast_data) ? forecast.forecast_data : []
    const lastHist = hist[hist.length - 1]
    const bDate = lastHist?.date || null

    const combined = hist.map((h, idx) => ({
      date: h.date,
      actualPrice: Number(h.price),
      predictedPrice: idx === hist.length - 1 ? Number(h.price) : null,
      expectedChangePercent: null,
      pointType: 'Actual Price',
    }))

    for (const p of pred) {
      combined.push({
        date: p.date,
        actualPrice: null,
        predictedPrice: Number(p.predicted_price),
        expectedChangePercent: p.expected_change_percent,
        pointType: 'ML Predicted Price',
      })
    }

    return { chartData: combined, boundaryDate: bDate }
  }, [forecast])

  const handleChartClick = (state) => {
    const activePayload = state?.activePayload?.[0]?.payload
    if (activePayload) {
      setSelectedPoint(activePayload)
    }
  }

  const ev = forecast?.evaluation || {}

  return (
    <section className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <TrendingUp className="text-cyan-400" size={20} />
            <h3 className="text-lg font-semibold text-white">
              ML Stock Price Forecasting (7, 10 &amp; 15 Trading Days) — {symbol}
            </h3>
            <span className="text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 font-medium">
              Chronological ML Regression
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Separate from Fundamental Strength Classification. Trained chronologically on historical market prices (weekends excluded).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950/60 p-0.5 text-xs">
            {HORIZONS.map((h) => (
              <button
                key={h.days}
                type="button"
                onClick={() => setHorizon(h.days)}
                className={`px-3 py-1.5 rounded-md font-medium transition ${
                  horizon === h.days
                    ? 'bg-cyan-500/20 text-cyan-300'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {h.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={fetchForecast}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800 disabled:opacity-50 transition"
          >
            <RefreshCw size={13} className={loading ? 'animate-spin' : ''} />
            Refresh
          </button>
        </div>
      </div>

      {/* Prominent Mandatory Prediction Disclaimer */}
      <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 flex items-start gap-3 text-xs">
        <ShieldAlert size={18} className="text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-1 text-slate-200">
          <p className="font-semibold text-amber-300">
            DISCLAIMER: Future stock prices displayed in this chart are ML-generated predictions, not actual market prices. These estimates are uncertain and are not guaranteed. Actual market prices may differ significantly.
          </p>
          <p className="text-slate-300">
            Predictions are based on historical data and model assumptions. They may not reflect future market events and should not be treated as guaranteed investment returns.
          </p>
        </div>
      </div>

      {loading ? (
        <div className="py-12 text-center text-sm text-slate-400">
          Training chronological ML regression models for {symbol} ({horizon} trading days)...
        </div>
      ) : error ? (
        <div className="rounded-xl border border-red-500/30 bg-red-950/20 p-4 flex items-start gap-3 text-sm text-red-300">
          <AlertTriangle size={18} className="shrink-0 mt-0.5" />
          <div>{error}</div>
        </div>
      ) : forecast ? (
        <>
          {/* Forecast Summary Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3.5">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">Latest Actual Closing Price</p>
              <p className="text-lg font-semibold text-white mt-1">
                {forecast.latest_actual_price != null ? Number(forecast.latest_actual_price).toFixed(2) : '—'}
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">{forecast.latest_actual_date}</p>
            </div>
            <div className={`bg-slate-950/60 border rounded-xl p-3.5 ${horizon === 7 ? 'border-cyan-500/50' : 'border-slate-800'}`}>
              <p className="text-[11px] uppercase tracking-wider text-slate-400">Predicted (7 Trading Days)</p>
              <p className="text-lg font-semibold text-emerald-400 mt-1">
                {forecast.predicted_price_7d != null ? Number(forecast.predicted_price_7d).toFixed(2) : '—'}
              </p>
            </div>
            <div className={`bg-slate-950/60 border rounded-xl p-3.5 ${horizon === 10 ? 'border-cyan-500/50' : 'border-slate-800'}`}>
              <p className="text-[11px] uppercase tracking-wider text-slate-400">Predicted (10 Trading Days)</p>
              <p className="text-lg font-semibold text-emerald-400 mt-1">
                {forecast.predicted_price_10d != null ? Number(forecast.predicted_price_10d).toFixed(2) : '—'}
              </p>
            </div>
            <div className={`bg-slate-950/60 border rounded-xl p-3.5 ${horizon === 15 ? 'border-cyan-500/50' : 'border-slate-800'}`}>
              <p className="text-[11px] uppercase tracking-wider text-slate-400">Predicted (15 Trading Days)</p>
              <p className="text-lg font-semibold text-emerald-400 mt-1">
                {forecast.predicted_price_15d != null ? Number(forecast.predicted_price_15d).toFixed(2) : '—'}
              </p>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3.5">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">Expected % Change ({horizon}D)</p>
              <p className={`text-lg font-semibold mt-1 ${forecast.expected_change_percent >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                {forecast.expected_change_percent != null
                  ? `${forecast.expected_change_percent >= 0 ? '+' : ''}${Number(forecast.expected_change_percent).toFixed(2)}%`
                  : '—'}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3">
              <span className="text-slate-400 block">Forecast Start Date</span>
              <span className="font-medium text-white">{forecast.forecast_start_date}</span>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3">
              <span className="text-slate-400 block">Forecast End Date</span>
              <span className="font-medium text-white">{forecast.forecast_end_date}</span>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3">
              <span className="text-slate-400 block">Model Name</span>
              <span className="font-medium text-white">{forecast.model_name}</span>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-3">
              <span className="text-slate-400 block">Last Updated</span>
              <span className="font-medium text-white">
                {forecast.last_updated ? new Date(forecast.last_updated).toLocaleString() : 'Live'}
              </span>
            </div>
          </div>

          {/* Interactive Forecast Chart */}
          <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3 text-xs text-slate-400">
              <span>Historical Window: {forecast.historical_range?.start_date} to {forecast.historical_range?.end_date}</span>
              <span>Click any point on the chart to inspect its details below.</span>
            </div>

            <ResponsiveContainer width="100%" height={350}>
              <ComposedChart data={chartData} onClick={handleChartClick}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis
                  dataKey="date"
                  tick={{ fill: 'var(--chart-text)', fontSize: 11 }}
                  minTickGap={24}
                />
                <YAxis
                  domain={['auto', 'auto']}
                  tick={{ fill: 'var(--chart-text)', fontSize: 11 }}
                  width={65}
                />
                <Tooltip content={<ForecastTooltip symbol={forecast.symbol} />} />
                <Legend />
                {boundaryDate && (
                  <ReferenceLine
                    x={boundaryDate}
                    stroke="#f59e0b"
                    strokeDasharray="4 4"
                    label={{ value: 'FORECAST STARTS HERE', fill: '#f59e0b', fontSize: 11, position: 'top' }}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="actualPrice"
                  name="Actual Price"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  dot={false}
                  activeDot={{ r: 5, fill: '#38bdf8' }}
                />
                <Line
                  type="monotone"
                  dataKey="predictedPrice"
                  name="ML Predicted Price"
                  stroke="#10b981"
                  strokeWidth={2.5}
                  strokeDasharray="5 4"
                  dot={{ r: 3, fill: '#10b981' }}
                  activeDot={{ r: 6, fill: '#10b981' }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>

          {/* Selected Point Inspector */}
          {selectedPoint && (
            <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/5 p-4 flex flex-wrap items-center justify-between gap-4 text-xs">
              <div>
                <p className="text-cyan-400 font-semibold uppercase tracking-wider">Selected Point Details</p>
                <p className="text-slate-200 mt-1">
                  <strong>{selectedPoint.date}</strong> · {forecast.symbol} ·{' '}
                  <span className="font-medium">{selectedPoint.pointType}</span>
                </p>
              </div>
              <div className="flex flex-wrap gap-5">
                <div>
                  <span className="text-slate-400 block">Price</span>
                  <span className="font-semibold text-white">
                    {selectedPoint.pointType === 'ML Predicted Price'
                      ? Number(selectedPoint.predictedPrice).toFixed(2)
                      : Number(selectedPoint.actualPrice).toFixed(2)}
                  </span>
                </div>
                {selectedPoint.pointType === 'ML Predicted Price' && selectedPoint.expectedChangePercent != null && (
                  <div>
                    <span className="text-slate-400 block">Expected % Change</span>
                    <span className="font-semibold text-emerald-400">
                      {selectedPoint.expectedChangePercent >= 0 ? '+' : ''}{Number(selectedPoint.expectedChangePercent).toFixed(2)}%
                    </span>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Chronological Out-of-Sample Evaluation */}
          <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4 space-y-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
              Chronological Out-of-Sample Evaluation ({horizon}-Day Horizon · {ev.test_samples || '—'} Test Samples)
            </h4>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
              <div><span className="text-slate-400 block">ML MAE</span><span className="font-semibold text-white">{ev.mae ?? '—'}</span></div>
              <div><span className="text-slate-400 block">ML RMSE</span><span className="font-semibold text-white">{ev.rmse ?? '—'}</span></div>
              <div><span className="text-slate-400 block">ML MAPE</span><span className="font-semibold text-white">{ev.mape_percent != null ? `${ev.mape_percent}%` : '—'}</span></div>
              <div><span className="text-slate-400 block">Baseline MAE</span><span className="font-semibold text-slate-300">{ev.baseline_mae ?? '—'}</span></div>
              <div><span className="text-slate-400 block">Baseline RMSE</span><span className="font-semibold text-slate-300">{ev.baseline_rmse ?? '—'}</span></div>
              <div><span className="text-slate-400 block">Baseline MAPE</span><span className="font-semibold text-slate-300">{ev.baseline_mape_percent != null ? `${ev.baseline_mape_percent}%` : '—'}</span></div>
            </div>
          </div>
        </>
      ) : null}
    </section>
  )
}
