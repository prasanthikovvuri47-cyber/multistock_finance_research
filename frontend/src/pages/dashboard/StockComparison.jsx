
import { useEffect, useMemo, useState } from 'react'
import {
  ArrowLeftRight,
  LoaderCircle,
  AlertCircle,
  Building2,
  TrendingUp,
  Activity,
  Brain,
  RefreshCw,
  CalendarDays,
  BarChart3,
} from 'lucide-react'

import { useAuth } from '../../context/AuthContext'
import api from '../../services/api'

const MAX_STOCKS = 4

const sections = [
  { key: 'profile', title: 'Company Overview', icon: Building2 },
  { key: 'fundamental', title: 'Fundamental Analysis', icon: TrendingUp },
  { key: 'technical', title: 'Technical Analysis', icon: Activity },
]

const ignoredKeys = [
  'metadata',
  'historical_data',
  'matched_rows',
  'raw_data',
  'income_statement',
  'balance_sheet',
  'cash_flow',
]

function flattenData(data, prefix = '', output = {}) {
  if (!data || typeof data !== 'object') return output
  if (Array.isArray(data)) return output

  Object.entries(data).forEach(([key, value]) => {
    if (ignoredKeys.includes(key.toLowerCase())) return

    const label = prefix ? `${prefix} / ${key}` : key

    if (
      value !== null &&
      typeof value === 'object' &&
      !Array.isArray(value)
    ) {
      flattenData(value, label, output)
    } else if (
      value !== null &&
      value !== undefined &&
      value !== '' &&
      !Array.isArray(value)
    ) {
      output[label] = value
    }
  })

  return output
}

function formatLabel(label) {
  return label
    .replaceAll('_', ' ')
    .replaceAll('/', ' / ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function formatValue(value) {
  if (value === null || value === undefined || value === '') return 'N/A'
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'

  if (typeof value === 'number') {
    return Number.isFinite(value)
      ? value.toLocaleString(undefined, { maximumFractionDigits: 2 })
      : 'N/A'
  }

  if (typeof value === 'string') {
    return value.length > 100
      ? `${value.slice(0, 97)}...`
      : value
  }

  return String(value)
}

function formatPrice(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return 'N/A'
  }

  return Number(value).toLocaleString('en-IN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })
}

function ComparisonTable({ title, icon: Icon, stocks, sectionKey }) {
  const rows = useMemo(() => {
    const flattened = stocks.map((stock) =>
      flattenData(stock[sectionKey])
    )

    const allKeys = [
      ...new Set(flattened.flatMap((item) => Object.keys(item))),
    ]

    return allKeys.map((key) => ({
      key,
      label: formatLabel(key),
      values: flattened.map((item) => item[key]),
    }))
  }, [stocks, sectionKey])

  const sectionLoading = stocks.some(
    (stock) => stock.loading?.[sectionKey]
  )

  const sectionErrors = stocks.filter(
    (stock) => stock.errors?.[sectionKey]
  )

  return (
    <section className="mb-6 overflow-hidden rounded-xl border border-slate-700 bg-slate-950/60">
      <div className="flex items-center justify-between border-b border-slate-700 px-5 py-4">
        <div className="flex items-center gap-3">
          <div className="rounded-lg bg-cyan-500/10 p-2">
            <Icon size={20} className="text-cyan-400" />
          </div>

          <div>
            <h3 className="font-semibold text-white">{title}</h3>
            <p className="text-xs text-slate-500">
              Side-by-side stock comparison
            </p>
          </div>
        </div>

        {sectionLoading && (
          <div className="flex items-center gap-2 text-xs text-cyan-400">
            <LoaderCircle size={15} className="animate-spin" />
            Loading
          </div>
        )}
      </div>

      {sectionErrors.length > 0 && (
        <div className="space-y-1 border-b border-slate-800 px-5 py-3">
          {sectionErrors.map((stock) => (
            <p key={stock.ticker} className="text-xs text-amber-300">
              {stock.ticker}: {stock.errors[sectionKey]}
            </p>
          ))}
        </div>
      )}

      {rows.length > 0 ? (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[600px] border-collapse text-sm">
            <thead>
              <tr className="bg-slate-900">
                <th className="sticky left-0 z-10 min-w-[190px] bg-slate-900 px-5 py-3 text-left font-medium text-slate-400">
                  Metric
                </th>

                {stocks.map((stock) => (
                  <th
                    key={stock.ticker}
                    className="min-w-[150px] px-5 py-3 text-left font-semibold text-cyan-300"
                  >
                    {stock.ticker}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {rows.map((row, index) => (
                <tr
                  key={row.key}
                  className={
                    index % 2 === 0
                      ? 'bg-slate-950/60'
                      : 'bg-slate-900/50'
                  }
                >
                  <td className="sticky left-0 z-10 border-t border-slate-800 bg-slate-950 px-5 py-3 font-medium text-slate-400">
                    {row.label}
                  </td>

                  {row.values.map((value, valueIndex) => (
                    <td
                      key={`${row.key}-${valueIndex}`}
                      className="border-t border-slate-800 px-5 py-3 text-slate-200"
                    >
                      {formatValue(value)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="px-5 py-8 text-center text-sm text-slate-500">
          {sectionLoading
            ? 'Waiting for analysis results...'
            : 'No comparison data available.'}
        </div>
      )}
    </section>
  )
}

function StockHeader({ stock }) {
  const name =
    stock.profile?.longName ||
    stock.profile?.shortName ||
    stock.profile?.name ||
    stock.profile?.company_name ||
    stock.ticker

  return (
    <div className="rounded-xl border border-slate-700 bg-slate-950/60 p-4">
      <div className="flex items-center gap-3">
        <div className="rounded-lg bg-cyan-500/10 p-3">
          <Building2 size={22} className="text-cyan-400" />
        </div>

        <div className="min-w-0">
          <h3 className="font-bold text-white">{stock.ticker}</h3>
          <p className="truncate text-sm text-slate-400">{name}</p>
          <p className="text-xs text-slate-500">
            {stock.profile?.sector || 'Company information'}
          </p>
        </div>
      </div>
    </div>
  )
}

function PredictionSection({ stocks }) {
  const availableStocks = stocks.filter((stock) => {
    return (
      stock.fundamental_ml ||
      stock.technical?.ml_prediction ||
      stock.technical?.machine_learning
    )
  })

  if (!availableStocks.length) return null

  return (
    <section className="mb-6 rounded-xl border border-slate-700 bg-slate-950/60 p-5">
      <div className="mb-4 flex items-center gap-3">
        <div className="rounded-lg bg-purple-500/10 p-2">
          <Brain size={20} className="text-purple-400" />
        </div>

        <div>
          <h3 className="font-semibold text-white">ML Predictions</h3>
          <p className="text-xs text-slate-500">
            Available machine-learning outputs
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
        {availableStocks.map((stock) => {
          const prediction =
            stock.technical?.ml_prediction ||
            stock.technical?.machine_learning ||
            stock.fundamental_ml

          return (
            <div
              key={stock.ticker}
              className="rounded-lg border border-slate-700 bg-slate-900 p-4"
            >
              <p className="mb-2 font-semibold text-cyan-300">
                {stock.ticker}
              </p>

              {Object.entries(flattenData(prediction)).map(
                ([key, value]) => (
                  <div
                    key={key}
                    className="flex justify-between gap-3 border-t border-slate-800 py-2 text-xs"
                  >
                    <span className="text-slate-400">
                      {formatLabel(key)}
                    </span>

                    <span className="text-right text-white">
                      {formatValue(value)}
                    </span>
                  </div>
                )
              )}
            </div>
          )
        })}
      </div>
    </section>
  )
}

// ==========================================================
// PRICE FORECAST CHART
// ==========================================================

function ForecastChart({ forecast }) {
  const historical = forecast.historical_data || []
  const predicted = forecast.forecast_data || []

  if (!historical.length || !predicted.length) {
    return (
      <div className="py-10 text-center text-sm text-slate-500">
        Chart data is not available.
      </div>
    )
  }

  const recentHistory = historical.slice(-30)
  const allPrices = [
    ...recentHistory.map((item) => Number(item.price)),
    ...predicted.flatMap((item) => [
      Number(item.predicted_price),
      Number(item.lower_bound),
      Number(item.upper_bound),
    ]),
  ].filter(Number.isFinite)

  const minimum = Math.min(...allPrices)
  const maximum = Math.max(...allPrices)
  const padding = (maximum - minimum) * 0.15 || 1

  const minPrice = minimum - padding
  const maxPrice = maximum + padding

  const width = 900
  const height = 320
  const left = 55
  const right = 20
  const top = 25
  const bottom = 45

  const chartWidth = width - left - right
  const chartHeight = height - top - bottom

  const totalPoints = recentHistory.length + predicted.length - 1

  const x = (index) =>
    left + (index / Math.max(totalPoints, 1)) * chartWidth

  const y = (price) =>
    top + ((maxPrice - price) / (maxPrice - minPrice)) * chartHeight

  const historicalPoints = recentHistory.map((item, index) => ({
    x: x(index),
    y: y(Number(item.price)),
  }))

  const forecastPoints = predicted.map((item, index) => ({
    x: x(recentHistory.length - 1 + index),
    y: y(Number(item.predicted_price)),
  }))

  const upperPoints = predicted.map((item, index) => ({
    x: x(recentHistory.length - 1 + index),
    y: y(Number(item.upper_bound)),
  }))

  const lowerPoints = predicted.map((item, index) => ({
    x: x(recentHistory.length - 1 + index),
    y: y(Number(item.lower_bound)),
  }))

  const linePath = (points) =>
    points
      .map((point, index) =>
        `${index === 0 ? 'M' : 'L'} ${point.x} ${point.y}`
      )
      .join(' ')

  const bandPoints = [
    ...upperPoints,
    ...lowerPoints.slice().reverse(),
  ]

  const bandPath =
    bandPoints
      .map((point, index) =>
        `${index === 0 ? 'M' : 'L'} ${point.x} ${point.y}`
      )
      .join(' ') + ' Z'

  const gridLines = [0, 1, 2, 3, 4].map((step) => {
    const price = maxPrice - ((maxPrice - minPrice) * step) / 4
    return { price, y: y(price) }
  })

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto min-w-[650px] w-full"
        role="img"
        aria-label="Historical stock prices and forecast with upper and lower bounds"
      >
        {gridLines.map((line, index) => (
          <g key={index}>
            <line
              x1={left}
              y1={line.y}
              x2={width - right}
              y2={line.y}
              stroke="#334155"
              strokeDasharray="4 5"
            />
            <text
              x={left - 8}
              y={line.y + 4}
              fill="#94a3b8"
              fontSize="11"
              textAnchor="end"
            >
              {line.price.toFixed(2)}
            </text>
          </g>
        ))}

        <path
          d={bandPath}
          fill="#06b6d4"
          fillOpacity="0.15"
          stroke="none"
        />

        <path
          d={linePath(historicalPoints)}
          fill="none"
          stroke="#38bdf8"
          strokeWidth="2.5"
          strokeLinejoin="round"
          strokeLinecap="round"
        />

        <path
          d={linePath(forecastPoints)}
          fill="none"
          stroke="#a78bfa"
          strokeWidth="2.5"
          strokeDasharray="6 4"
          strokeLinejoin="round"
          strokeLinecap="round"
        />

        <line
          x1={x(recentHistory.length - 1)}
          y1={top}
          x2={x(recentHistory.length - 1)}
          y2={height - bottom}
          stroke="#64748b"
          strokeDasharray="4 4"
        />

        <text
          x={left}
          y={height - 12}
          fill="#94a3b8"
          fontSize="11"
        >
          {recentHistory[0]?.date}
        </text>

        <text
          x={x(recentHistory.length - 1)}
          y={height - 12}
          fill="#94a3b8"
          fontSize="11"
          textAnchor="middle"
        >
          {recentHistory[recentHistory.length - 1]?.date}
        </text>

        <text
          x={width - right}
          y={height - 12}
          fill="#94a3b8"
          fontSize="11"
          textAnchor="end"
        >
          {predicted[predicted.length - 1]?.date}
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap gap-5 text-xs text-slate-400">
        <span className="flex items-center gap-2">
          <span className="h-0.5 w-5 bg-sky-400" />
          Historical price
        </span>

        <span className="flex items-center gap-2">
          <span className="h-0.5 w-5 border-t-2 border-dashed border-purple-400" />
          Predicted price
        </span>

        <span className="flex items-center gap-2">
          <span className="h-3 w-5 rounded-sm bg-cyan-400/20" />
          Forecast range
        </span>
      </div>
    </div>
  )
}


// ==========================================================
// WATCHLIST MULTI-STOCK OVERLAY CHART
// ==========================================================

const OVERLAY_COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#c084fc']

function getHistoricalRows(payload) {
  const raw = payload?.historical_data ?? payload?.data ?? payload
  if (Array.isArray(raw)) return raw
  if (!raw || typeof raw !== 'object') return []

  // Support a records-style response.
  // Support pandas DataFrame JSON with orient='split'.
  if (Array.isArray(raw.data) && Array.isArray(raw.columns)) {
    return raw.data.map((values, index) => {
      const row = Object.fromEntries(raw.columns.map((column, columnIndex) => [column, values[columnIndex]]))
      row.date = raw.index?.[index] ?? row.date ?? row.Date
      return row
    })
  }

  const keys = Object.keys(raw)
  if (!keys.length) return []
  if (raw[keys[0]] && typeof raw[keys[0]] === 'object' && !Array.isArray(raw[keys[0]])) {
    const dates = new Set()
    keys.forEach((column) => Object.keys(raw[column] || {}).forEach((date) => dates.add(date)))
    return [...dates].sort().map((date) => {
      const row = { date }
      keys.forEach((column) => { row[column] = raw[column]?.[date] })
      return row
    })
  }
  return []
}

function WatchlistOverlayChart({ stocks, period, token }) {
  const [series, setSeries] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [visible, setVisible] = useState({})

  const tickerKey = stocks.map((stock) => stock.ticker).join('|')

  useEffect(() => {
    let cancelled = false
    const loadHistory = async () => {
      if (stocks.length < 2) {
        setSeries([])
        return
      }
      setLoading(true)
      setError('')
      const headers = token ? { Authorization: `Bearer ${token}` } : {}
      const results = await Promise.all(stocks.map(async (stock) => {
        try {
          const response = await api.get(
            `/stocks/${encodeURIComponent(stock.ticker)}/analysis`,
            { headers, params: { period, interval: '1d' }, timeout: 45000 }
          )
          const rows = getHistoricalRows(response.data)
          const points = rows.map((row) => {
            const close = Number(row.Close ?? row.close ?? row.close_price ?? row.Adj_Close ?? row['Adj Close'])
            const date = row.date ?? row.Date ?? row.index ?? row.timestamp
            return { date: date ? String(date).slice(0, 10) : '', close }
          }).filter((point) => Number.isFinite(point.close) && point.close > 0)
          return { ticker: stock.ticker, points }
        } catch (requestError) {
          return { ticker: stock.ticker, points: [], error: requestError.response?.data?.detail || 'Historical prices unavailable.' }
        }
      }))
      if (!cancelled) {
        const usable = results.filter((item) => item.points.length > 1)
        setSeries(usable)
        setVisible(Object.fromEntries(usable.map((item) => [item.ticker, true])))
        const failures = results.filter((item) => item.error)
        if (!usable.length) setError(failures[0]?.error || 'No historical price data returned by the API.')
        else if (failures.length) setError(`Could not load: ${failures.map((item) => item.ticker).join(', ')}`)
        setLoading(false)
      }
    }
    loadHistory()
    return () => { cancelled = true }
  }, [tickerKey, period, token])

  const activeSeries = series.filter((item) => visible[item.ticker])
  const normalized = activeSeries.map((item) => {
    const base = item.points[0]?.close
    return { ...item, points: item.points.map((point) => ({ ...point, value: (point.close / base) * 100 })) }
  })
  const allValues = normalized.flatMap((item) => item.points.map((point) => point.value))
  const minValue = allValues.length ? Math.min(...allValues) : 95
  const maxValue = allValues.length ? Math.max(...allValues) : 105
  const spread = maxValue - minValue || 1
  const pad = spread * 0.12
  const low = minValue - pad
  const high = maxValue + pad
  const width = 900
  const height = 330
  const left = 58
  const right = 22
  const top = 22
  const bottom = 42
  const chartWidth = width - left - right
  const chartHeight = height - top - bottom
  const x = (index, count) => left + (index / Math.max(count - 1, 1)) * chartWidth
  const y = (value) => top + ((high - value) / (high - low)) * chartHeight

  return (
    <section className="mb-6 rounded-xl border border-slate-700 bg-slate-950/60 p-5 md:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-semibold text-white">Watchlist Multi-Stock Overlay</h3>
          <p className="mt-1 text-xs text-slate-400">Compare percentage performance from a common starting value of 100</p>
        </div>
        <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs text-cyan-300">{period} · Daily</span>
      </div>

      {loading && <div className="flex items-center gap-2 py-8 text-sm text-cyan-300"><LoaderCircle size={17} className="animate-spin" />Loading historical prices for selected stocks...</div>}
      {error && <p className="mb-3 text-xs text-amber-300">{error}</p>}

      {!loading && normalized.length > 0 && (
        <>
          <div className="mb-4 flex flex-wrap gap-3">
            {series.map((item) => {
              const originalIndex = stocks.findIndex((stock) => stock.ticker === item.ticker)
              const color = OVERLAY_COLORS[Math.max(originalIndex, 0) % OVERLAY_COLORS.length]
              return (
                <label key={item.ticker} className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                  <input type="checkbox" checked={!!visible[item.ticker]} onChange={(event) => setVisible((current) => ({ ...current, [item.ticker]: event.target.checked }))} />
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
                  {item.ticker}
                </label>
              )
            })}
          </div>

          <div className="w-full overflow-x-auto">
            <svg viewBox={`0 0 ${width} ${height}`} className="h-auto min-w-[620px] w-full" role="img" aria-label="Normalized historical performance comparison for selected stocks">
              {[0, 1, 2, 3, 4].map((step) => {
                const value = high - ((high - low) * step) / 4
                const yy = y(value)
                return <g key={step}><line x1={left} y1={yy} x2={width - right} y2={yy} stroke="#334155" strokeDasharray="4 5" /><text x={left - 9} y={yy + 4} textAnchor="end" fill="#94a3b8" fontSize="11">{value.toFixed(1)}</text></g>
              })}
              <line x1={left} y1={y(100)} x2={width - right} y2={y(100)} stroke="#64748b" strokeDasharray="3 5" />
              {normalized.map((item) => {
                const originalIndex = stocks.findIndex((stock) => stock.ticker === item.ticker)
                const color = OVERLAY_COLORS[Math.max(originalIndex, 0) % OVERLAY_COLORS.length]
                const path = item.points.map((point, index) => `${index === 0 ? 'M' : 'L'} ${x(index, item.points.length)} ${y(point.value)}`).join(' ')
                return <g key={item.ticker}><path d={path} fill="none" stroke={color} strokeWidth="2.6" strokeLinejoin="round" strokeLinecap="round" /><circle cx={x(item.points.length - 1, item.points.length)} cy={y(item.points[item.points.length - 1].value)} r="3.5" fill={color} /></g>
              })}
              <text x={left} y={height - 12} fill="#94a3b8" fontSize="11">Start</text>
              <text x={width - right} y={height - 12} textAnchor="end" fill="#94a3b8" fontSize="11">Latest</text>
              <text x={left + 4} y={y(100) - 7} fill="#94a3b8" fontSize="10">Baseline 100</text>
            </svg>
          </div>
          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
            {normalized.map((item) => {
              const first = item.points[0]
              const last = item.points[item.points.length - 1]
              const change = last.value - 100
              const originalIndex = stocks.findIndex((stock) => stock.ticker === item.ticker)
              const color = OVERLAY_COLORS[Math.max(originalIndex, 0) % OVERLAY_COLORS.length]
              return <div key={item.ticker} className="rounded-lg border border-slate-800 bg-slate-900 p-3"><p className="text-xs text-slate-400">{item.ticker}</p><p className={`mt-1 text-lg font-semibold ${change >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>{change >= 0 ? '+' : ''}{change.toFixed(2)}%</p><p className="text-[11px] text-slate-500">Since {first.date || 'start'} · latest {formatPrice(last.close)}</p><span className="mt-2 block h-1 rounded" style={{ backgroundColor: color }} /></div>
            })}
          </div>
        </>
      )}
      {!loading && !error && normalized.length === 0 && <p className="py-8 text-center text-sm text-slate-500">Run Compare Stocks to load the overlay graph.</p>}
      <p className="mt-3 text-[11px] leading-5 text-slate-500">Prices are rebased to 100 at each stock's first available observation. This compares percentage movement, not actual share prices.</p>
    </section>
  )
}

// ==========================================================
// QUICK PRICE FORECASTER
// ==========================================================

function QuickPriceForecaster({ token, availableTickers }) {
  const [symbol, setSymbol] = useState(
    availableTickers[0] || 'INFY.NS'
  )
  const [horizon, setHorizon] = useState('week')
  const [forecast, setForecast] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const fetchForecast = async (selectedHorizon = horizon) => {
    if (!symbol.trim()) {
      setError('Please enter a stock symbol.')
      return
    }

    setLoading(true)
    setError('')
    setForecast(null)

    try {
      const response = await api.get(
        `/stocks/${encodeURIComponent(symbol.trim().toUpperCase())}/forecast`,
        {
          headers: token
            ? { Authorization: `Bearer ${token}` }
            : {},
          params: {
            horizon: selectedHorizon,
            period: '1y',
          },
          timeout: 45000,
        }
      )

      setForecast(response.data)
      setHorizon(selectedHorizon)
    } catch (requestError) {
      setError(
        requestError.response?.data?.detail ||
        'Unable to generate forecast. Please check the stock symbol and try again.'
      )
    } finally {
      setLoading(false)
    }
  }

  const growth = Number(forecast?.expected_growth_percent || 0)
  const isPositive = growth >= 0

  return (
    <section className="mb-6 rounded-xl border border-slate-700 bg-slate-950/60 p-5 md:p-6">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="rounded-lg bg-purple-500/10 p-3">
            <BarChart3 size={22} className="text-purple-400" />
          </div>

          <div>
            <h3 className="text-lg font-semibold text-white">
              Quick Price Forecaster
            </h3>
            <p className="text-xs text-slate-400">
              Historical price trends and statistical forecasts
            </p>
          </div>
        </div>

        <span className="rounded-full border border-purple-500/30 bg-purple-500/10 px-3 py-1 text-xs text-purple-300">
          Statistical forecast
        </span>
      </div>

      <div className="mb-5 grid grid-cols-1 gap-3 md:grid-cols-[1fr_auto]">
        <div>
          <label className="mb-2 block text-xs font-medium text-slate-400">
            Stock symbol
          </label>

          <input
            value={symbol}
            onChange={(event) => setSymbol(event.target.value.toUpperCase())}
            placeholder="Example: INFY.NS"
            className="w-full rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-white outline-none focus:border-cyan-500"
          />
        </div>

        <div className="flex items-end">
          <button
            type="button"
            onClick={() => fetchForecast()}
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-5 py-3 font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60 md:w-auto"
          >
            {loading ? (
              <LoaderCircle size={18} className="animate-spin" />
            ) : (
              <RefreshCw size={18} />
            )}
            {loading ? 'Generating...' : 'Generate Forecast'}
          </button>
        </div>
      </div>

      <div className="mb-5">
        <p className="mb-2 text-xs font-medium text-slate-400">
          Forecast period
        </p>

        <div className="flex gap-3">
          <button
            type="button"
            onClick={() => fetchForecast('week')}
            disabled={loading}
            className={`rounded-lg px-5 py-2.5 text-sm font-semibold transition disabled:opacity-50 ${
              horizon === 'week'
                ? 'bg-cyan-500 text-slate-950'
                : 'border border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-500'
            }`}
          >
            <span className="flex items-center gap-2">
              <CalendarDays size={15} />
              1 Week
            </span>
          </button>

          <button
            type="button"
            onClick={() => fetchForecast('month')}
            disabled={loading}
            className={`rounded-lg px-5 py-2.5 text-sm font-semibold transition disabled:opacity-50 ${
              horizon === 'month'
                ? 'bg-cyan-500 text-slate-950'
                : 'border border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-500'
            }`}
          >
            <span className="flex items-center gap-2">
              <CalendarDays size={15} />
              1 Month
            </span>
          </button>
        </div>
      </div>

      {error && (
        <div className="mb-5 flex items-start gap-2 rounded-lg border border-red-500/20 bg-red-500/10 p-3 text-sm text-red-300">
          <AlertCircle size={17} className="mt-0.5 shrink-0" />
          {error}
        </div>
      )}

      {forecast && (
        <>
          <div className="mb-5 grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-slate-700 bg-slate-900 p-4">
              <p className="mb-2 text-xs text-slate-400">Current price</p>
              <p className="text-2xl font-bold text-white">
                {formatPrice(forecast.current_price)}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {forecast.symbol}
              </p>
            </div>

            <div className="rounded-xl border border-slate-700 bg-slate-900 p-4">
              <p className="mb-2 text-xs text-slate-400">Predicted price</p>
              <p className="text-2xl font-bold text-cyan-300">
                {formatPrice(forecast.predicted_price)}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {forecast.horizon === 'week' ? '5 trading days' : '21 trading days'}
              </p>
            </div>

            <div className="rounded-xl border border-slate-700 bg-slate-900 p-4">
              <p className="mb-2 text-xs text-slate-400">Expected growth</p>
              <p
                className={`text-2xl font-bold ${
                  isPositive ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                {isPositive ? '+' : ''}{growth.toFixed(2)}%
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Statistical estimate
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-slate-700 bg-slate-900 p-4 md:p-5">
            <div className="mb-4">
              <h4 className="font-semibold text-white">
                Historical vs Predicted Price
              </h4>
              <p className="mt-1 text-xs text-slate-400">
                {forecast.symbol} · {forecast.horizon === 'week' ? 'One week forecast' : 'One month forecast'}
              </p>
            </div>

            <ForecastChart forecast={forecast} />

            <div className="mt-5 overflow-x-auto">
              <table className="w-full min-w-[500px] text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-700 text-slate-400">
                    <th className="px-3 py-3">Date</th>
                    <th className="px-3 py-3">Predicted</th>
                    <th className="px-3 py-3">Lower bound</th>
                    <th className="px-3 py-3">Upper bound</th>
                  </tr>
                </thead>

                <tbody>
                  {forecast.forecast_data?.map((item) => (
                    <tr
                      key={item.date}
                      className="border-b border-slate-800 text-slate-300"
                    >
                      <td className="px-3 py-3">{item.date}</td>
                      <td className="px-3 py-3 font-semibold text-cyan-300">
                        {formatPrice(item.predicted_price)}
                      </td>
                      <td className="px-3 py-3 text-slate-400">
                        {formatPrice(item.lower_bound)}
                      </td>
                      <td className="px-3 py-3 text-slate-400">
                        {formatPrice(item.upper_bound)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-4 rounded-lg border border-amber-500/20 bg-amber-500/5 p-3">
            <p className="text-xs leading-5 text-amber-200">
              <strong>Disclaimer:</strong> {forecast.disclaimer}
            </p>
            <p className="mt-2 text-xs text-slate-500">
              Method: {forecast.method}. Confidence interval: {forecast.confidence_level}.
            </p>
          </div>
        </>
      )}

      {!forecast && !error && !loading && (
        <div className="rounded-lg border border-dashed border-slate-700 px-4 py-8 text-center">
          <BarChart3 size={28} className="mx-auto mb-2 text-slate-500" />
          <p className="text-sm text-slate-400">
            Select a stock and generate a forecast to view price predictions.
          </p>
        </div>
      )}
    </section>
  )
}

// ==========================================================
// MAIN STOCK COMPARISON COMPONENT
// ==========================================================

export default function StockComparison() {
  const { token } = useAuth()

  const [tickersText, setTickersText] = useState('INFY.NS, TCS.NS')
  const [period, setPeriod] = useState('1y')
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [completedCount, setCompletedCount] = useState(0)

  const tickers = useMemo(
    () =>
      [
        ...new Set(
          tickersText
            .split(',')
            .map((item) => item.trim().toUpperCase())
            .filter(Boolean)
        ),
      ],
    [tickersText]
  )

  const compareStocks = async (event) => {
    event.preventDefault()

    setError('')
    setResults([])
    setCompletedCount(0)

    if (tickers.length < 2) {
      setError('Enter at least two stock symbols.')
      return
    }

    if (tickers.length > MAX_STOCKS) {
      setError('You can compare a maximum of four stocks.')
      return
    }

    if (
      tickers.some(
        (ticker) => !/^[A-Z0-9.^=_-]{1,30}$/.test(ticker)
      )
    ) {
      setError('One or more stock symbols are invalid.')
      return
    }

    setLoading(true)

    const headers = token
      ? { Authorization: `Bearer ${token}` }
      : {}

    const initialResults = tickers.map((ticker) => ({
      ticker,
      profile: null,
      fundamental: null,
      fundamental_ml: null,
      technical: null,
      errors: {},
      loading: {
        profile: true,
        fundamental: true,
        technical: true,
      },
    }))

    setResults(initialResults)

    const updateStock = (ticker, updates) => {
      setResults((previous) =>
        previous.map((stock) =>
          stock.ticker === ticker
            ? { ...stock, ...updates }
            : stock
        )
      )
    }

    const requests = [
      {
        key: 'profile',
        url: (ticker) =>
          `/stocks/${encodeURIComponent(ticker)}/profile`,
      },
      {
        key: 'fundamental',
        url: (ticker) =>
          `/stocks/${encodeURIComponent(ticker)}/fundamental-analysis`,
      },
      {
        key: 'technical',
        url: (ticker) =>
          `/stocks/${encodeURIComponent(ticker)}/technical-analysis`,
        params: true,
      },
    ]

    await Promise.all(
      tickers.map(async (ticker) => {
        await Promise.all(
          requests.map(async (request) => {
            try {
              const response = await api.get(
                request.url(ticker),
                {
                  headers,
                  timeout: 45000,
                  ...(request.params
                    ? { params: { period, interval: '1d' } }
                    : {}),
                }
              )

              updateStock(ticker, {
                [request.key]: response.data,
                loading: {
                  ...initialResults.find(
                    (item) => item.ticker === ticker
                  ).loading,
                  [request.key]: false,
                },
              })
            } catch (requestError) {
              const message =
                requestError.code === 'ECONNABORTED'
                  ? 'Request timed out. Try again.'
                  : requestError.response?.data?.detail ||
                    'Unable to load this section.'

              setResults((previous) =>
                previous.map((stock) =>
                  stock.ticker === ticker
                    ? {
                        ...stock,
                        errors: {
                          ...stock.errors,
                          [request.key]: message,
                        },
                        loading: {
                          ...stock.loading,
                          [request.key]: false,
                        },
                      }
                    : stock
                )
              )
            }
          })
        )

        setCompletedCount((count) => count + 1)
      })
    )

    setLoading(false)
  }

  const hasResults = results.length > 0

  return (
    <section
      id="stock-comparison"
      className="mb-8 rounded-xl border border-slate-800 bg-slate-900 p-5 md:p-7"
    >
      <div className="mb-6 flex items-center gap-3">
        <div className="rounded-lg bg-cyan-500/10 p-3">
          <ArrowLeftRight size={23} className="text-cyan-400" />
        </div>

        <div>
          <h2 className="text-xl font-semibold text-white">
            Stock Comparison
          </h2>

          <p className="text-sm text-slate-400">
            Compare company performance, financial health and technical indicators.
          </p>
        </div>
      </div>

      <form
        onSubmit={compareStocks}
        className="mb-5 grid grid-cols-1 gap-3 md:grid-cols-[1fr_150px_auto]"
      >
        <input
          value={tickersText}
          onChange={(event) => setTickersText(event.target.value)}
          placeholder="INFY.NS, TCS.NS, RELIANCE.NS"
          aria-label="Stock symbols separated by commas"
          className="min-w-0 rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-white outline-none focus:border-cyan-500"
        />

        <select
          value={period}
          onChange={(event) => setPeriod(event.target.value)}
          aria-label="Analysis period"
          className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-3 text-white outline-none focus:border-cyan-500"
        >
          <option value="3mo">3 Months</option>
          <option value="6mo">6 Months</option>
          <option value="1y">1 Year</option>
          <option value="5y">5 Years</option>
        </select>

        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-500 px-5 py-3 font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {loading ? (
            <LoaderCircle size={18} className="animate-spin" />
          ) : (
            <RefreshCw size={18} />
          )}

          {loading ? 'Loading results...' : 'Compare Stocks'}
        </button>
      </form>

      {error && (
        <div className="mb-5 flex items-center gap-2 rounded-lg border border-red-500/20 bg-red-500/10 p-3 text-sm text-red-300">
          <AlertCircle size={17} />
          {error}
        </div>
      )}

      {loading && (
        <div className="mb-5 rounded-lg border border-cyan-500/20 bg-cyan-500/5 p-3">
          <div className="mb-2 flex justify-between text-xs text-slate-300">
            <span>Loading stock information</span>
            <span>
              {completedCount}/{tickers.length} stocks completed
            </span>
          </div>

          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-cyan-400 transition-all"
              style={{
                width: `${(completedCount / tickers.length) * 100}%`,
              }}
            />
          </div>

          <p className="mt-2 text-xs text-slate-500">
            Results appear as each analysis request finishes.
          </p>
        </div>
      )}

      {hasResults && (
        <>
          <div className="mb-6 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {results.map((stock) => (
              <StockHeader key={stock.ticker} stock={stock} />
            ))}
          </div>

          {sections.map((section) => (
            <ComparisonTable
              key={section.key}
              title={section.title}
              icon={section.icon}
              stocks={results}
              sectionKey={section.key}
            />
          ))}

          <WatchlistOverlayChart stocks={results} period={period} token={token} />

          <PredictionSection stocks={results} />

          {!loading && (
            <div className="mt-4 flex items-center gap-2 text-xs text-slate-500">
              <Activity size={15} />
              Comparison completed. Values reflect the data returned by the backend.
            </div>
          )}
        </>
      )}

      <div className="mt-8 border-t border-slate-800 pt-6">
        <QuickPriceForecaster
          token={token}
          availableTickers={tickers}
        />
      </div>
    </section>
  )
}
