
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'

import {
  Activity,
  ArrowLeft,
  RefreshCw,
  BarChart3,
} from 'lucide-react'

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  ReferenceLine,
} from 'recharts'

import {
  createChart,
  CandlestickSeries,
  HistogramSeries,
  ColorType,
} from 'lightweight-charts'

import { useAuth } from '../../context/AuthContext'
import api from '../../services/api'
import ThemeSelector from '../../components/ThemeSelector'
import DynamicPriceForecast from '../../components/DynamicPriceForecast'

// ======================================================
// INTERACTIVE CANDLESTICK CHART
// ======================================================

function CandlestickChart({ data }) {
  const chartContainerRef = useRef(null)

  useEffect(() => {
    const container = chartContainerRef.current

    if (!container || !data.length) return

    const chart = createChart(container, {
      width: container.clientWidth,
      height: 430,

      layout: {
        background: {
          type: ColorType.Solid,
          color: '#0f172a',
        },
        textColor: '#94a3b8',
      },

      grid: {
        vertLines: {
          color: '#1e293b',
        },
        horzLines: {
          color: '#1e293b',
        },
      },

      crosshair: {
        mode: 0,
      },

      rightPriceScale: {
        borderColor: '#334155',
      },

      timeScale: {
        borderColor: '#334155',
        timeVisible: false,
        secondsVisible: false,
      },

      handleScroll: true,
      handleScale: true,
    })

    // Candlestick series
    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#22c55e',
      downColor: '#ef4444',
      borderUpColor: '#22c55e',
      borderDownColor: '#ef4444',
      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',
    })

    const candleData = data
      .filter(
        (item) =>
          item.Open != null &&
          item.High != null &&
          item.Low != null &&
          item.Close != null
      )
      .map((item) => ({
        time: item.date,
        open: Number(item.Open),
        high: Number(item.High),
        low: Number(item.Low),
        close: Number(item.Close),
      }))
      .filter(
        (item) =>
          Number.isFinite(item.open) &&
          Number.isFinite(item.high) &&
          Number.isFinite(item.low) &&
          Number.isFinite(item.close)
      )
      .sort((a, b) => a.time.localeCompare(b.time))

    candleSeries.setData(candleData)

    // Volume histogram
    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: {
        type: 'volume',
      },
      priceScaleId: '',
      lastValueVisible: false,
      priceLineVisible: false,
    })

    volumeSeries.setData(
      data
        .filter(
          (item) =>
            item.Volume != null &&
            item.Open != null &&
            item.Close != null
        )
        .map((item) => ({
          time: item.date,
          value: Number(item.Volume),
          color:
            Number(item.Close) >= Number(item.Open)
              ? 'rgba(34, 197, 94, 0.45)'
              : 'rgba(239, 68, 68, 0.45)',
        }))
        .filter(
          (item) =>
            Number.isFinite(item.value) && item.value >= 0
        )
        .sort((a, b) => a.time.localeCompare(b.time))
    )

    // Keep volume in the lower part of the chart
    chart.priceScale('').applyOptions({
      scaleMargins: {
        top: 0.82,
        bottom: 0,
      },
    })

    chart.timeScale().fitContent()

    // Responsive chart
    const resizeObserver = new ResizeObserver((entries) => {
      if (!entries.length) return

      const { width } = entries[0].contentRect

      if (width > 0) {
        chart.applyOptions({
          width,
        })
      }
    })

    resizeObserver.observe(container)

    return () => {
      resizeObserver.disconnect()
      chart.remove()
    }
  }, [data])

  return (
    <div
      ref={chartContainerRef}
      className="w-full"
      style={{ minHeight: '430px' }}
    />
  )
}

// ======================================================
// STOCK DETAILS PAGE
// ======================================================

function StockDetails() {
  const { symbol } = useParams()
  const [searchParams] = useSearchParams()
  const { token } = useAuth()

  const [analysis, setAnalysis] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [period, setPeriod] = useState('1y')
  const [preferencesLoaded, setPreferencesLoaded] = useState(false)
  const [fundamentalAnalysis, setFundamentalAnalysis] = useState(null)
  const [fundamentalLoading, setFundamentalLoading] = useState(false)
  const [fundamentalError, setFundamentalError] = useState('')
  const [technicalAnalysis, setTechnicalAnalysis] = useState(null)
  const [technicalLoading, setTechnicalLoading] = useState(false)
  const [technicalError, setTechnicalError] = useState('')
  const [riskAnalysis, setRiskAnalysis] = useState(null)
  const [riskLoading, setRiskLoading] = useState(false)
  const [riskError, setRiskError] = useState('')
  const [supervisorLoading, setSupervisorLoading] = useState(false)
  const [supervisorError, setSupervisorError] = useState('')
  const [supervisorResult, setSupervisorResult] = useState(null)
  const requestedAgent = searchParams.get('agent')
  const validAgents = ['fundamental', 'technical', 'risk', 'news', 'supervisor']
  const normalizeRequestedAgent = (key) => {
    if (key === 'fundamentalMl') return 'fundamental'
    if (key === 'harRv') return 'risk'
    return validAgents.includes(key) ? key : 'fundamental'
  }
  const [activeAgent, setActiveAgent] = useState(normalizeRequestedAgent(requestedAgent))

  useEffect(() => {
    if (requestedAgent) setActiveAgent(normalizeRequestedAgent(requestedAgent))
  }, [requestedAgent])

  const fetchRiskAnalysis = async () => {
    if (!symbol || !token) return
    try {
      setRiskLoading(true)
      setRiskError('')
      const response = await api.get(
        `/stocks/${encodeURIComponent(symbol)}/risk-analysis`,
        {
          params: { period, interval: '1d' },
          headers: { Authorization: `Bearer ${token}` },
        }
      )
      setRiskAnalysis(response.data)
    } catch (err) {
      console.error('Risk analysis error:', err)
      setRiskError(err.response?.data?.detail || 'Unable to load risk analysis.')
    } finally {
      setRiskLoading(false)
    }
  }

  const runSupervisingAgent = async () => {
    if (!symbol || !token) return
    try {
      setSupervisorLoading(true)
      setSupervisorError('')
      setSupervisorResult(null)

      const market = symbol.endsWith('.NS')
        ? 'NSE'
        : symbol.endsWith('.BO')
          ? 'BSE'
          : 'US'

      const createResponse = await api.post(
        '/research/',
        {
          ticker: symbol,
          market,
          requested_period: period,
        },
        { headers: { Authorization: `Bearer ${token}` } }
      )

      const taskId = createResponse.data?.id ?? createResponse.data?.task_id
      if (!taskId) {
        throw new Error('Research task was created without a task ID.')
      }

      await api.post(
        `/research/${taskId}/execute`,
        {},
        { headers: { Authorization: `Bearer ${token}` } }
      )

      const resultResponse = await api.get(
        `/research/${taskId}`,
        { headers: { Authorization: `Bearer ${token}` } }
      )
      setSupervisorResult(resultResponse.data?.report || resultResponse.data?.result || resultResponse.data)
    } catch (err) {
      console.error('Supervising agent error:', err)
      setSupervisorError(
        err.response?.data?.detail ||
        err.message ||
        'Unable to run the supervising agent.'
      )
    } finally {
      setSupervisorLoading(false)
    }
  }

  // Fetch stock analysis
  const fetchAnalysis = async () => {
    try {
      setLoading(true)
      setError('')

      const response = await api.get(
        `/stocks/${encodeURIComponent(symbol)}/analysis`,
        {
          params: {
            period,
            interval: '1d',
          },
          headers: {
            Authorization: `Bearer ${token}`,
          },
        }
      )

      setAnalysis(response.data)
    } catch (err) {
      console.error('Stock analysis error:', err)

      setError(
        err.response?.data?.detail ||
        'Unable to load stock analysis.'
      )
    } finally {
      setLoading(false)
    }
  }


  // Fetch Fundamental Analysis independently so a failure here
  // does not prevent the historical stock page from loading.
  const fetchFundamentalAnalysis = async () => {
    if (!symbol || !token) return

    try {
      setFundamentalLoading(true)
      setFundamentalError('')

      const response = await api.get(
        `/stocks/${encodeURIComponent(symbol)}/fundamental-analysis`,
        {
          headers: {
            Authorization: `Bearer ${token}`,
          },
        }
      )

      setFundamentalAnalysis(response.data)
    } catch (err) {
      console.error('Fundamental analysis error:', err)
      setFundamentalError(
        err.response?.data?.detail ||
        'Unable to load fundamental analysis.'
      )
    } finally {
      setFundamentalLoading(false)
    }
  }

  // Fetch Technical Analysis Agent independently when the user clicks its button.
  const fetchTechnicalAnalysis = async () => {
    if (!symbol || !token) return

    try {
      setTechnicalLoading(true)
      setTechnicalError('')

      const response = await api.get(
        `/stocks/${encodeURIComponent(symbol)}/technical-analysis`,
        {
          params: { period, interval: '1d' },
          headers: { Authorization: `Bearer ${token}` },
        }
      )

      setTechnicalAnalysis(response.data)
    } catch (err) {
      console.error('Technical analysis error:', err)
      setTechnicalError(
        err.response?.data?.detail || 'Unable to load technical analysis.'
      )
    } finally {
      setTechnicalLoading(false)
    }
  }

  // Load the user's saved preferences before fetching stock analysis
  useEffect(() => {
    const loadPreferences = async () => {
      setPreferencesLoaded(false)

      try {
        if (!token) return

        const response = await api.get('/preferences/', {
          headers: {
            Authorization: `Bearer ${token}`,
          },
        })

        const savedPeriod = response.data?.default_analysis_period
        const allowedPeriods = ['1mo', '3mo', '6mo', '1y', '5y']

        if (allowedPeriods.includes(savedPeriod)) {
          setPeriod(savedPeriod)
        }
      } catch (err) {
        // A 404 means the user has not saved preferences yet.
        // Keep the default period of 1y in that case.
        if (err.response?.status !== 404) {
          console.error('Unable to load user preferences:', err)
        }
      } finally {
        setPreferencesLoaded(true)
      }
    }

    loadPreferences()
  }, [token])

  // Fetch stock analysis only after preferences have been loaded
  useEffect(() => {
    if (!preferencesLoaded) return

    if (symbol && token) {
      fetchAnalysis()
    } else {
      setLoading(false)
    }
  }, [symbol, period, token, preferencesLoaded])


  // Reset agent results when the selected stock changes.
  // Agents run only when their respective buttons are clicked.
  useEffect(() => {
    setFundamentalAnalysis(null)
    setFundamentalError('')
    setTechnicalAnalysis(null)
    setTechnicalError('')
    setRiskAnalysis(null)
    setRiskError('')
    setSupervisorResult(null)
    setSupervisorError('')
  }, [symbol])

  const summary = analysis?.summary
  const historicalData = analysis?.historical_data || []

  const formatPrice = (value) => {
    if (value === null || value === undefined) return 'N/A'

    return Number(value).toLocaleString('en-IN', {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })
  }

  const formatNumber = (value) => {
    if (value === null || value === undefined) return 'N/A'

    return Number(value).toLocaleString('en-IN')
  }


  const formatFinancialValue = (value) => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return 'N/A'
    }

    return Number(value).toLocaleString('en-IN', {
      notation: 'compact',
      maximumFractionDigits: 2,
    })
  }

  const formatPercent = (value) => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return 'N/A'
    }

    return `${Number(value).toFixed(2)}%`
  }

  const formatRatio = (value) => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return 'N/A'
    }

    return Number(value).toFixed(2)
  }

  const chartData = useMemo(
    () =>
      historicalData.map((item) => ({
        ...item,
        date: String(item.Date || item.index || '').slice(0, 10),
      })),
    [historicalData]
  )

  // Technical-agent history contains the EMA and volatility series.
  // Keep it separate from the general stock-history charts above.
  const technicalChartData = useMemo(
    () =>
      (technicalAnalysis?.historical_data || [])
        .map((item) => ({
          date: String(item.Date || item.date || item.index || '').slice(0, 10),
          Close: item.Close == null ? null : Number(item.Close),
          EMA20: item.EMA20 == null ? null : Number(item.EMA20),
          EMA50: item.EMA50 == null ? null : Number(item.EMA50),
          Historical_Volatility:
            item.Historical_Volatility == null
              ? null
              : Number(item.Historical_Volatility),
        }))
        .filter((item) => item.date),
    [technicalAnalysis]
  )

  const technicalConditions =
    technicalAnalysis?.technical_conditions ?? technicalAnalysis?.conditions ?? []
  const modelScores =
    technicalAnalysis?.ml_analysis?.model_scores_percent ??
    technicalAnalysis?.ml_analysis?.probabilities ?? {}

  const performancePositive = Number(summary?.daily_change) >= 0

  const metricCards = [
    {
      title: 'Closing Price',
      value:
        summary?.close !== null && summary?.close !== undefined
          ? `₹ ${formatPrice(summary.close)}`
          : 'N/A',
    },
    {
      title: 'Daily Change',
      value:
        summary?.daily_change_percent !== null &&
        summary?.daily_change_percent !== undefined
          ? `${summary.daily_change_percent}%`
          : 'N/A',
      color: performancePositive
        ? 'text-emerald-400'
        : 'text-red-400',
    },
    {
      title: 'Trading Volume',
      value: formatNumber(summary?.volume),
    },
    {
      title: 'RSI (14)',
      value: formatPrice(summary?.rsi),
    },
  ]

  // Loading
  if (loading) {
    return (
      <div className="min-h-screen bg-slate-950 text-white flex items-center justify-center">
        <div className="text-center">
          <RefreshCw
            className="animate-spin text-cyan-400 mx-auto mb-4"
            size={32}
          />
          <p className="text-slate-400">
            Loading stock analysis...
          </p>
        </div>
      </div>
    )
  }

  // Error
  if (error) {
    return (
      <div className="min-h-screen bg-slate-950 text-white p-8">
        <div className="max-w-3xl mx-auto bg-slate-900 border border-red-500/30 rounded-xl p-8">

          <h2 className="text-xl font-bold text-red-400">
            Stock Analysis Failed
          </h2>

          <p className="text-slate-400 mt-3">
            {error}
          </p>

          <div className="flex gap-3 mt-6">
            <button
              onClick={fetchAnalysis}
              className="px-4 py-2 bg-cyan-500 text-slate-950 rounded-lg font-semibold"
            >
              Try Again
            </button>

            <Link
              to="/dashboard"
              className="px-4 py-2 bg-slate-800 rounded-lg"
            >
              Dashboard
            </Link>
          </div>

        </div>
      </div>
    )
  }

  // Main page
  return (
    <div className="min-h-screen bg-slate-950 text-white">

      {/* Header */}
      <header className="bg-slate-900 border-b border-slate-800 px-5 md:px-8 py-5">
        <div className="max-w-7xl mx-auto flex items-center justify-between gap-4">

          <div className="flex items-center gap-3">
            <Activity className="text-cyan-400" size={28} />

            <div>
              <h1 className="font-bold">
                Multi-Agent Stock Research
              </h1>
              <p className="text-xs text-slate-400">
                Stock Analysis
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4">
            <ThemeSelector compact />
            <Link
              to="/dashboard"
              className="flex items-center gap-2 text-sm text-cyan-400 hover:text-cyan-300"
            >
              <ArrowLeft size={18} />
              Dashboard
            </Link>
          </div>

        </div>
      </header>

      <main className="max-w-7xl mx-auto p-5 md:p-8">

        {/* Stock Title */}
        <section className="flex flex-col md:flex-row md:items-center justify-between gap-5 mb-8">

          <div>
            <p className="text-sm text-slate-400">
              Stock Symbol
            </p>

            <h1 className="text-3xl md:text-4xl font-bold mt-1">
              {analysis?.symbol || symbol}
            </h1>

            <p className="text-sm text-slate-400 mt-2">
              Historical Stock Analysis · {analysis?.period}
            </p>
          </div>

          <div className="flex flex-wrap gap-3">

            <select
              value={period}
              onChange={(event) => setPeriod(event.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-4 py-3 text-white"
            >
              <option value="1mo">1 Month</option>
              <option value="3mo">3 Months</option>
              <option value="6mo">6 Months</option>
              <option value="1y">1 Year</option>
              <option value="5y">5 Years</option>
            </select>

            <button
              onClick={fetchAnalysis}
              className="flex items-center gap-2 bg-cyan-500 text-slate-950 px-4 py-3 rounded-lg font-semibold hover:bg-cyan-400"
            >
              <RefreshCw size={17} />
              Refresh
            </button>

          </div>
        </section>

        {/* Beginner guide */}
        <section className="mb-6 rounded-2xl border border-cyan-500/20 bg-gradient-to-r from-cyan-500/10 via-slate-900 to-slate-900 p-5 md:p-6">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 rounded-xl bg-cyan-400/10 p-2 text-cyan-300"><Activity size={20} /></div>
            <div>
              <h2 className="font-semibold text-white">Your stock research, explained simply</h2>
              <p className="mt-1 max-w-4xl text-sm leading-6 text-slate-300">
                Start with the price and its recent movement. Then explore company fundamentals to understand business strength,
                technical analysis to understand price trends, news to understand market sentiment, and risk analysis to understand
                possible losses and uncertainty. HAR-RV estimates volatility—not whether the share price will rise or fall.
              </p>
            </div>
          </div>
        </section>

        {/* Summary Cards */}
        <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5 mb-8">

          {metricCards.map((metric) => (
            <div
              key={metric.title}
              className="bg-slate-900 border border-slate-800 rounded-xl p-6"
            >
              <p className="text-sm text-slate-400">
                {metric.title}
              </p>

              <h2 className={`text-2xl font-bold mt-4 ${metric.color || 'text-white'}`}>
                {metric.value}
              </h2>
            </div>
          ))}

        </section>

        {/* NEW: Candlestick Chart */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">

          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">

            <div className="flex items-center gap-3">
              <BarChart3 className="text-cyan-400" size={23} />

              <div>
                <h2 className="text-xl font-semibold">
                  Candlestick Chart
                </h2>

                <p className="text-sm text-slate-400">
                  Open, High, Low, Close and Trading Volume
                </p>
              </div>
            </div>

            <div className="flex flex-wrap gap-4 text-xs">
              <span className="flex items-center gap-2 text-emerald-400">
                <span className="w-3 h-3 rounded-sm bg-emerald-500" />
                Bullish
              </span>

              <span className="flex items-center gap-2 text-red-400">
                <span className="w-3 h-3 rounded-sm bg-red-500" />
                Bearish
              </span>
            </div>

          </div>

          {chartData.length === 0 ? (
            <p className="text-slate-400 py-10 text-center">
              No candlestick data available.
            </p>
          ) : (
            <CandlestickChart data={chartData} />
          )}

          <p className="text-xs text-slate-500 mt-3">
            Use your mouse wheel to zoom and drag to move through historical prices.
          </p>

        </section>

        {/* Historical Price Chart */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">

          <div className="flex items-center gap-3 mb-6">
            <BarChart3 className="text-cyan-400" size={23} />

            <div>
              <h2 className="text-xl font-semibold">
                Historical Price Chart
              </h2>

              <p className="text-sm text-slate-400">
                Closing price and moving averages
              </p>
            </div>
          </div>

          {chartData.length === 0 ? (
            <p className="text-slate-400 py-10 text-center">
              No historical price data available.
            </p>
          ) : (
            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid
                    stroke="#334155"
                    strokeDasharray="3 3"
                  />

                  <XAxis
                    dataKey="date"
                    stroke="#94a3b8"
                    minTickGap={35}
                    tick={{ fontSize: 11 }}
                  />

                  <YAxis
                    stroke="#94a3b8"
                    domain={['auto', 'auto']}
                    tick={{ fontSize: 11 }}
                  />

                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: '1px solid #334155',
                      borderRadius: '8px',
                      color: '#fff',
                    }}
                  />

                  <Legend />

                  <Line
                    type="monotone"
                    dataKey="Close"
                    name="Closing Price"
                    stroke="#22d3ee"
                    strokeWidth={2}
                    dot={false}
                    connectNulls
                  />

                  <Line
                    type="monotone"
                    dataKey="MA20"
                    name="MA20"
                    stroke="#facc15"
                    strokeWidth={1.5}
                    dot={false}
                    connectNulls
                  />

                  <Line
                    type="monotone"
                    dataKey="MA50"
                    name="MA50"
                    stroke="#a78bfa"
                    strokeWidth={1.5}
                    dot={false}
                    connectNulls
                  />

                  <Line
                    type="monotone"
                    dataKey="MA200"
                    name="MA200"
                    stroke="#fb923c"
                    strokeWidth={1.5}
                    dot={false}
                    connectNulls
                  />

                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

        </section>

        {/* Volume Chart */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">

          <h2 className="text-xl font-semibold mb-6">
            Trading Volume
          </h2>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid
                  stroke="#334155"
                  strokeDasharray="3 3"
                />

                <XAxis
                  dataKey="date"
                  stroke="#94a3b8"
                  minTickGap={35}
                  tick={{ fontSize: 11 }}
                />

                <YAxis
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />

                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '8px',
                  }}
                />

                <Bar dataKey="Volume" fill="#0891b2" />
              </BarChart>
            </ResponsiveContainer>
          </div>

        </section>

        {/* RSI Chart */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">

          <h2 className="text-xl font-semibold mb-2">
            Relative Strength Index (RSI)
          </h2>

          <p className="text-sm text-slate-400 mb-6">
            RSI values between 0 and 100
          </p>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid
                  stroke="#334155"
                  strokeDasharray="3 3"
                />

                <XAxis
                  dataKey="date"
                  stroke="#94a3b8"
                  minTickGap={35}
                  tick={{ fontSize: 11 }}
                />

                <YAxis
                  domain={[0, 100]}
                  stroke="#94a3b8"
                />

                <Tooltip />

                <ReferenceLine
                  y={70}
                  stroke="#f87171"
                  strokeDasharray="5 5"
                />

                <ReferenceLine
                  y={30}
                  stroke="#34d399"
                  strokeDasharray="5 5"
                />

                <Line
                  type="monotone"
                  dataKey="RSI"
                  name="RSI"
                  stroke="#c084fc"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />

              </LineChart>
            </ResponsiveContainer>
          </div>

        </section>

        {/* MACD Chart */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">

          <h2 className="text-xl font-semibold mb-6">
            MACD Analysis
          </h2>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid
                  stroke="#334155"
                  strokeDasharray="3 3"
                />

                <XAxis
                  dataKey="date"
                  stroke="#94a3b8"
                  minTickGap={35}
                  tick={{ fontSize: 11 }}
                />

                <YAxis stroke="#94a3b8" />

                <Tooltip />

                <ReferenceLine
                  y={0}
                  stroke="#64748b"
                />

                <Legend />

                <Line
                  type="monotone"
                  dataKey="MACD"
                  stroke="#22d3ee"
                  name="MACD"
                  dot={false}
                  connectNulls
                />

                <Line
                  type="monotone"
                  dataKey="MACD_Signal"
                  stroke="#facc15"
                  name="Signal"
                  dot={false}
                  connectNulls
                />

                <Line
                  type="monotone"
                  dataKey="MACD_Histogram"
                  stroke="#a78bfa"
                  name="Histogram"
                  dot={false}
                  connectNulls
                />

              </LineChart>
            </ResponsiveContainer>
          </div>

        </section>

        {/* Technical Summary */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-6 mb-8">

          <h2 className="text-xl font-semibold mb-5">
            Technical Analysis Summary
          </h2>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">

            {[
              ['MA5', summary?.ma5],
              ['MA20', summary?.ma20],
              ['MA50', summary?.ma50],
              ['MA200', summary?.ma200],
              ['RSI', summary?.rsi],
              ['MACD', summary?.macd],
              ['MACD Signal', summary?.macd_signal],
              ['MACD Histogram', summary?.macd_histogram],
            ].map(([label, value]) => (
              <div
                key={label}
                className="bg-slate-950 rounded-lg p-4"
              >
                <p className="text-xs text-slate-400">
                  {label}
                </p>

                <p className="text-lg font-semibold mt-2">
                  {formatPrice(value)}
                </p>
              </div>
            ))}

          </div>

          <div className="mt-6 p-4 bg-cyan-500/10 border border-cyan-500/20 rounded-lg">

            <p className="text-sm text-slate-400">
              Moving Average Crossover
            </p>

            <p className="text-cyan-400 font-semibold mt-2">
              {summary?.ma_crossover || 'Not available'}
            </p>

          </div>

        </section>

        {/* Latest OHLC Information */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-6 mb-8">

          <h2 className="text-xl font-semibold mb-5">
            Latest Trading Information
          </h2>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-5">

            {[
              ['Open', historicalData.at(-1)?.Open],
              ['High', historicalData.at(-1)?.High],
              ['Low', historicalData.at(-1)?.Low],
              ['Close', historicalData.at(-1)?.Close],
            ].map(([label, value]) => (
              <div key={label}>
                <p className="text-sm text-slate-400">
                  {label}
                </p>

                <p className="text-lg font-semibold mt-2">
                  {value == null ? 'N/A' : formatPrice(value)}
                </p>
              </div>
            ))}

          </div>

        </section>

        {/* Dynamic Statistical Price Forecast */}
        <div className="mb-8">
          <DynamicPriceForecast symbol={analysis?.symbol || symbol} period={period} />
        </div>

        {/* Unified 5-Agent Selector */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">
          <div className="mb-5">
            <h2 className="text-xl font-semibold">Five-Agent Research Workspace</h2>
            <p className="text-sm text-slate-400 mt-1">
              Four specialist agents coordinated by the Supervisor Agent. Fundamental ML is integrated inside Fundamental Analysis, and HAR-RV Volatility is integrated inside Risk Analysis.
            </p>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            {[
              { id: 'fundamental', label: '1. Fundamental (+ ML)', icon: BarChart3 },
              { id: 'technical', label: '2. Technical', icon: Activity },
              { id: 'risk', label: '3. Risk (+ HAR-RV)', icon: Activity },
              { id: 'news', label: '4. News & Sentiment', icon: BarChart3 },
              { id: 'supervisor', label: '5. Supervisor', icon: Activity },
            ].map(({ id, label, icon: Icon }) => (
              <button key={id} type="button" onClick={() => setActiveAgent(id)}
                aria-pressed={activeAgent === id}
                className={`flex min-h-20 flex-col items-center justify-center gap-2 rounded-lg border px-3 py-4 text-sm font-semibold transition ${activeAgent === id ? 'border-cyan-400 bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-400' : 'border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500 hover:bg-slate-800'}`}>
                <Icon size={20} />{label}
              </button>
            ))}
          </div>
          {['fundamental', 'technical', 'risk'].includes(activeAgent) && (
            <div className="mt-4">
              <button type="button"
                onClick={activeAgent === 'fundamental' ? fetchFundamentalAnalysis : activeAgent === 'technical' ? fetchTechnicalAnalysis : fetchRiskAnalysis}
                disabled={activeAgent === 'fundamental' ? fundamentalLoading : activeAgent === 'technical' ? technicalLoading : riskLoading || !token}
                className="rounded-lg bg-cyan-500 px-4 py-2.5 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50">
                {activeAgent === 'fundamental' ? (fundamentalLoading ? 'Running Fundamental Agent...' : 'Run Fundamental Analysis') : activeAgent === 'technical' ? (technicalLoading ? 'Running Technical Agent...' : 'Run Technical Analysis') : (riskLoading ? 'Running Risk Agent...' : 'Run Risk Analysis')}
              </button>
            </div>
          )}
          {activeAgent === 'news' && (
            <p className="mt-4 text-xs text-amber-300">News &amp; Sentiment runs automatically as part of Full Research. Click “Run Full Research” to load its latest articles and sentiment analysis.</p>
          )}
          <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-slate-500">Run individual specialist agents above, or run the Supervisor Agent to generate the consolidated five-agent report.</p>
            <button onClick={runSupervisingAgent} disabled={supervisorLoading || !token}
              className="flex items-center gap-2 rounded-lg bg-violet-500 px-4 py-2.5 font-semibold text-white hover:bg-violet-400 disabled:opacity-50">
              <Activity size={16} className={supervisorLoading ? 'animate-pulse' : ''} />
              {supervisorLoading ? 'Running Full Research...' : supervisorResult ? 'Refresh Full Research' : 'Run Full Research'}
            </button>
          </div>
        </section>

        {activeAgent === 'technical' && (
<>
        {/* Technical Analysis Agent Results */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">
          <div className="mb-5">
            <h2 className="text-xl font-semibold">Technical Analysis Agent</h2>
            <p className="mt-2 max-w-3xl text-xs leading-5 text-slate-500">Technical indicators describe historical price and volume behaviour. They help explain trends; they do not guarantee future returns.</p>
            <p className="text-sm text-slate-400 mt-1">
              SMA, EMA, RSI, MACD, historical volatility, technical conditions and experimental ML classification
            </p>
          </div>

          {technicalLoading ? (
            <div className="py-10 text-center text-slate-400">
              <RefreshCw className="animate-spin text-violet-400 mx-auto mb-3" size={26} />
              Running technical analysis...
            </div>
          ) : technicalError ? (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-4">
              <p className="font-semibold text-red-400">Technical analysis unavailable</p>
              <p className="text-sm text-slate-300 mt-2">{technicalError}</p>
              <button onClick={fetchTechnicalAnalysis} className="mt-3 text-sm font-semibold text-violet-400 hover:text-violet-300">
                Try again
              </button>
            </div>
          ) : !technicalAnalysis ? (
            <p className="text-slate-400 py-6 text-center">
              Technical analysis has not been run yet. Click "Run Technical Analysis" above.
            </p>
          ) : (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 mb-6">
                {Object.entries(technicalAnalysis.indicators || {}).map(([key, value]) => (
                  <div key={key} className="bg-slate-950 border border-slate-800 rounded-lg p-4">
                    <p className="text-xs text-slate-400">{key.replaceAll('_', ' ')}</p>
                    <p className="text-lg font-semibold text-white mt-2">
                      {typeof value === 'number' ? value.toLocaleString('en-IN', { maximumFractionDigits: 3 }) : value == null ? 'N/A' : String(value)}
                    </p>
                  </div>
                ))}
              </div>

              {/* EMA20 and EMA50 history from the Technical Analysis Agent */}
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 mb-6">
                <h3 className="font-semibold mb-1">Exponential Moving Averages (EMA)</h3>
                <p className="text-xs text-slate-400 mb-4">EMA20 and EMA50 calculated from the technical agent's historical data</p>
                {technicalChartData.some((item) => item.EMA20 != null || item.EMA50 != null) ? (
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={technicalChartData}>
                        <CartesianGrid stroke="#334155" strokeDasharray="3 3" />
                        <XAxis dataKey="date" stroke="#94a3b8" minTickGap={35} tick={{ fontSize: 11 }} />
                        <YAxis stroke="#94a3b8" domain={['auto', 'auto']} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', color: '#fff' }} />
                        <Legend />
                        <Line type="monotone" dataKey="EMA20" name="EMA 20" stroke="#22d3ee" strokeWidth={2} dot={false} connectNulls />
                        <Line type="monotone" dataKey="EMA50" name="EMA 50" stroke="#facc15" strokeWidth={2} dot={false} connectNulls />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <p className="text-sm text-slate-500 py-8 text-center">EMA historical series are not available in this response.</p>
                )}
              </div>

              {/* Historical volatility history from the Technical Analysis Agent */}
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 mb-6">
                <h3 className="font-semibold mb-1">Historical Volatility (20-day)</h3>
                <p className="text-xs text-slate-400 mb-4">Historical volatility values returned by the technical agent, in percent</p>
                {technicalChartData.some((item) => item.Historical_Volatility != null) ? (
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={technicalChartData}>
                        <CartesianGrid stroke="#334155" strokeDasharray="3 3" />
                        <XAxis dataKey="date" stroke="#94a3b8" minTickGap={35} tick={{ fontSize: 11 }} />
                        <YAxis stroke="#94a3b8" domain={['auto', 'auto']} tickFormatter={(value) => `${value}%`} />
                        <Tooltip formatter={(value) => [`${Number(value).toFixed(2)}%`, 'Historical Volatility']} contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', color: '#fff' }} />
                        <Line type="monotone" dataKey="Historical_Volatility" name="Historical Volatility" stroke="#c084fc" strokeWidth={2} dot={false} connectNulls />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <p className="text-sm text-slate-500 py-8 text-center">Historical volatility series are not available in this response.</p>
                )}
              </div>

              {Array.isArray(technicalConditions) && technicalConditions.length > 0 && (
                <div className="mb-6">
                  <h3 className="font-semibold mb-3">Technical Conditions</h3>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {technicalConditions.map((condition, index) => (
                      <div key={condition.name || condition.condition || index} className="bg-slate-950 rounded-lg p-4">
                        <p className="text-sm text-slate-400">{condition.name || condition.condition || `Condition ${index + 1}`}</p>
                        <p className="font-semibold text-white mt-1">
                          {condition.status ?? condition.result ?? condition.value ?? JSON.stringify(condition)}
                        </p>
                        {condition.description && <p className="text-xs text-slate-500 mt-1">{condition.description}</p>}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {technicalAnalysis.ml_analysis && (
                <div className="bg-violet-500/10 border border-violet-500/20 rounded-lg p-5">
                  <h3 className="font-semibold text-violet-300 mb-3">Experimental ML Prediction</h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    <div>
                      <p className="text-xs text-slate-400">Predicted Trend</p>
                      <p className="text-xl font-bold mt-1">
                        {technicalAnalysis.ml_analysis.prediction || technicalAnalysis.ml_analysis.predicted_class || technicalAnalysis.ml_analysis.label || 'N/A'}
                      </p>
                    </div>
                    {Object.keys(modelScores).length > 0 && (
                      <div className="sm:col-span-2">
                        <p className="text-xs text-slate-400 mb-2">Model Scores</p>
                        <div className="flex flex-wrap gap-3">
                          {Object.entries(modelScores).map(([label, score]) => (
                            <span key={label} className="text-sm bg-slate-950 rounded-md px-3 py-2">
                              {label}: {typeof score === 'number' ? `${score.toFixed(2)}%` : String(score)}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                  <p className="text-xs text-amber-300 mt-4">
                    {technicalAnalysis.ml_analysis.warning || 'Experimental model output only. Its test performance was below the majority-class baseline, so do not treat this prediction as a reliable trading signal.'}
                  </p>
                </div>
              )}

              {technicalAnalysis.metadata && (
                <p className="text-xs text-slate-500 mt-4">
                  {technicalAnalysis.metadata.source || 'Technical indicators calculated from historical market data'}
                  {technicalAnalysis.metadata.retrieved_at ? ` · Retrieved ${new Date(technicalAnalysis.metadata.retrieved_at).toLocaleString()}` : ''}
                </p>
              )}
            </>
          )}
        </section>
        </>
        )}

        {activeAgent === 'fundamental' && (
        <>
        {/* Fundamental Analysis */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
            <div>
              <h2 className="text-xl font-semibold">Fundamental Analysis</h2>
              <p className="mt-2 max-w-3xl text-xs leading-5 text-slate-500">Understand the company behind the share: growth, profitability, debt and valuation. No single ratio should be used alone.</p>
              <p className="text-sm text-slate-400 mt-1">
                Financial performance, profitability, stability, valuation and peer comparison
              </p>
            </div>

            <button
              onClick={fetchFundamentalAnalysis}
              disabled={fundamentalLoading}
              className="flex items-center justify-center gap-2 bg-cyan-500 text-slate-950 px-4 py-2.5 rounded-lg font-semibold hover:bg-cyan-400 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <RefreshCw size={16} className={fundamentalLoading ? 'animate-spin' : ''} />
              {fundamentalLoading ? 'Loading...' : 'Refresh Fundamentals'}
            </button>
          </div>

          {fundamentalLoading && !fundamentalAnalysis ? (
            <div className="py-10 text-center text-slate-400">
              <RefreshCw className="animate-spin text-cyan-400 mx-auto mb-3" size={26} />
              Loading fundamental analysis...
            </div>
          ) : fundamentalError ? (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-4">
              <p className="font-semibold text-red-400">Fundamental analysis unavailable</p>
              <p className="text-sm text-slate-300 mt-2">{fundamentalError}</p>
              <button
                onClick={fetchFundamentalAnalysis}
                className="mt-3 text-sm font-semibold text-cyan-400 hover:text-cyan-300"
              >
                Try again
              </button>
            </div>
          ) : !fundamentalAnalysis ? (
            <p className="text-slate-400 py-6 text-center">
              Fundamental analysis has not been loaded yet.
            </p>
          ) : (
            <>
              <div className="mb-6">
                <h3 className="text-lg font-semibold">
                  {fundamentalAnalysis.company_name || fundamentalAnalysis.symbol}
                </h3>
                <p className="text-sm text-slate-400 mt-1">
                  {fundamentalAnalysis.sector || 'Sector unavailable'}
                  {fundamentalAnalysis.industry ? ` · ${fundamentalAnalysis.industry}` : ''}
                </p>
              </div>

              {/* Growth, profitability, stability and valuation metrics */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
                {[
                  {
                    label: 'Revenue Growth',
                    value: formatPercent(fundamentalAnalysis.revenue_earnings?.revenue_growth_percent),
                  },
                  {
                    label: 'Earnings Growth',
                    value: formatPercent(fundamentalAnalysis.revenue_earnings?.earnings_growth_percent),
                  },
                  {
                    label: 'Profit Margin',
                    value: formatPercent(fundamentalAnalysis.profitability?.profit_margin_percent),
                  },
                  {
                    label: 'Return on Equity (ROE)',
                    value: formatPercent(fundamentalAnalysis.profitability?.return_on_equity_percent),
                  },
                  {
                    label: 'Debt-to-Equity',
                    value: formatRatio(
                      fundamentalAnalysis.financial_stability?.debt_to_equity_ratio ??
                      fundamentalAnalysis.financial_stability?.debt_to_equity_percent
                    ),
                  },
                  {
                    label: 'P/E Ratio',
                    value: fundamentalAnalysis.valuation?.pe_ratio ?? 'N/A',
                  },
                  {
                    label: 'P/B Ratio',
                    value: fundamentalAnalysis.valuation?.pb_ratio ?? 'N/A',
                  },
                  {
                    label: 'Net Income',
                    value: formatFinancialValue(fundamentalAnalysis.profitability?.net_income),
                  },
                ].map((metric) => (
                  <div
                    key={metric.label}
                    className="bg-slate-950 border border-slate-800 rounded-lg p-4"
                  >
                    <p className="text-xs text-slate-400">{metric.label}</p>
                    <p className="text-xl font-bold text-white mt-2">{metric.value}</p>
                  </div>
                ))}
              </div>

              {/* Revenue and earnings history */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 mb-8">
                <div className="bg-slate-950 border border-slate-800 rounded-lg p-4">
                  <h3 className="font-semibold mb-3">Revenue History</h3>
                  {(fundamentalAnalysis.revenue_earnings?.revenue_history || []).length === 0 ? (
                    <p className="text-sm text-slate-500">Revenue history unavailable.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm text-left">
                        <thead className="text-slate-400 border-b border-slate-800">
                          <tr>
                            <th className="py-2 pr-3">Financial period</th>
                            <th className="py-2 text-right">Reported value</th>
                          </tr>
                        </thead>
                        <tbody>
                          {fundamentalAnalysis.revenue_earnings.revenue_history.map((item, index) => (
                            <tr key={`${item.period}-${index}`} className="border-b border-slate-800/70">
                              <td className="py-2 pr-3 text-slate-300">
                                {String(item.period).slice(0, 10)}
                              </td>
                              <td className="py-2 text-right text-white">
                                {formatFinancialValue(item.value)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                <div className="bg-slate-950 border border-slate-800 rounded-lg p-4">
                  <h3 className="font-semibold mb-3">Earnings History</h3>
                  {(fundamentalAnalysis.revenue_earnings?.earnings_history || []).length === 0 ? (
                    <p className="text-sm text-slate-500">Earnings history unavailable.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm text-left">
                        <thead className="text-slate-400 border-b border-slate-800">
                          <tr>
                            <th className="py-2 pr-3">Financial period</th>
                            <th className="py-2 text-right">Reported value</th>
                          </tr>
                        </thead>
                        <tbody>
                          {fundamentalAnalysis.revenue_earnings.earnings_history.map((item, index) => (
                            <tr key={`${item.period}-${index}`} className="border-b border-slate-800/70">
                              <td className="py-2 pr-3 text-slate-300">
                                {String(item.period).slice(0, 10)}
                              </td>
                              <td className="py-2 text-right text-white">
                                {formatFinancialValue(item.value)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>

              {/* Financial stability details */}
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 mb-8">
                <h3 className="font-semibold mb-4">Financial Stability</h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <p className="text-xs text-slate-400">Total Debt</p>
                    <p className="text-lg font-semibold mt-1">
                      {formatFinancialValue(fundamentalAnalysis.financial_stability?.total_debt)}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-400">Shareholders' Equity</p>
                    <p className="text-lg font-semibold mt-1">
                      {formatFinancialValue(fundamentalAnalysis.financial_stability?.shareholders_equity)}
                    </p>
                  </div>
                </div>
              </div>

              {/* Peer comparison */}
              <div className="mb-8">
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                  <div>
                    <h3 className="text-lg font-semibold">Industry Peer Comparison</h3>
                    <p className="text-sm text-slate-400 mt-1">
                      Comparison with companies in the same industry
                    </p>
                  </div>
                  <span className={`text-xs px-3 py-1 rounded-full ${
                    fundamentalAnalysis.peer_comparison?.status === 'available'
                      ? 'bg-emerald-500/10 text-emerald-400'
                      : 'bg-amber-500/10 text-amber-400'
                  }`}>
                    {fundamentalAnalysis.peer_comparison?.status === 'available'
                      ? `${fundamentalAnalysis.peer_comparison.peer_count} peers found`
                      : 'Peer data unavailable'}
                  </span>
                </div>

                {fundamentalAnalysis.peer_comparison?.status === 'available' ? (
                  <div className="space-y-6">
                    <div className="overflow-x-auto border border-slate-800 rounded-lg">
                      <table className="w-full min-w-[1120px] text-xs text-left">
                        <thead className="bg-slate-950 text-slate-400">
                          <tr>
                            <th className="p-3">Company</th>
                            <th className="p-3">Period / Units</th>
                            <th className="p-3 text-right">Revenue</th>
                            <th className="p-3 text-right">Rev Growth</th>
                            <th className="p-3 text-right">Net Profit</th>
                            <th className="p-3 text-right">Margin</th>
                            <th className="p-3 text-right">EPS</th>
                            <th className="p-3 text-right">ROE</th>
                            <th className="p-3 text-right">ROA</th>
                            <th className="p-3 text-right">Debt/Equity</th>
                            <th className="p-3 text-right">P/E</th>
                            <th className="p-3 text-right">P/B</th>
                            <th className="p-3 text-right">OCF</th>
                            <th className="p-3 text-right">FCF</th>
                          </tr>
                        </thead>
                        <tbody>
                          {[
                            {
                              symbol: fundamentalAnalysis.symbol,
                              company_name: `${fundamentalAnalysis.company_name || fundamentalAnalysis.symbol} (Selected)`,
                              financial_period: fundamentalAnalysis.peer_comparison.financial_period,
                              units: fundamentalAnalysis.currency || 'Reported',
                              metrics: fundamentalAnalysis.peer_comparison.company_metrics,
                              isCurrent: true,
                            },
                            ...(fundamentalAnalysis.peer_comparison.peers || []).map((peer) => ({
                              ...peer,
                              isCurrent: false,
                            })),
                          ].map((company) => (
                            <tr
                              key={company.symbol}
                              className={`border-t border-slate-800 ${
                                company.isCurrent ? 'bg-cyan-500/10' : 'bg-slate-900'
                              }`}
                            >
                              <td className="p-3">
                                <p className="font-semibold text-white">{company.company_name}</p>
                                <p className="text-[11px] text-slate-500">{company.symbol}</p>
                              </td>
                              <td className="p-3 text-slate-300">
                                <p>{company.financial_period || 'N/A'}</p>
                                <p className="text-[11px] text-slate-500">
                                  {company.units || company.currency || 'Reported'}
                                  {company.period_note ? ` · ${company.period_note}` : ''}
                                </p>
                              </td>
                              <td className="p-3 text-right">{company.metrics?.revenue != null ? formatFinancialValue(company.metrics.revenue) : 'N/A'}</td>
                              <td className="p-3 text-right">{formatPercent(company.metrics?.revenue_growth_percent)}</td>
                              <td className="p-3 text-right">{company.metrics?.net_profit != null ? formatFinancialValue(company.metrics.net_profit) : 'N/A'}</td>
                              <td className="p-3 text-right">{formatPercent(company.metrics?.profit_margin_percent)}</td>
                              <td className="p-3 text-right">{company.metrics?.eps ?? 'N/A'}</td>
                              <td className="p-3 text-right">{formatPercent(company.metrics?.return_on_equity_percent)}</td>
                              <td className="p-3 text-right">{formatPercent(company.metrics?.return_on_assets_percent)}</td>
                              <td className="p-3 text-right">
                                {formatRatio(
                                  company.metrics?.debt_to_equity_ratio ??
                                  company.metrics?.debt_to_equity_percent
                                )}
                              </td>
                              <td className="p-3 text-right">{company.metrics?.pe_ratio ?? 'N/A'}</td>
                              <td className="p-3 text-right">{company.metrics?.pb_ratio ?? 'N/A'}</td>
                              <td className="p-3 text-right">{company.metrics?.operating_cash_flow != null ? formatFinancialValue(company.metrics.operating_cash_flow) : 'N/A'}</td>
                              <td className="p-3 text-right">{company.metrics?.free_cash_flow != null ? formatFinancialValue(company.metrics.free_cash_flow) : 'N/A'}</td>
                            </tr>
                          ))}
                          {fundamentalAnalysis.peer_comparison.peer_average_metrics && (
                            <tr className="border-t border-slate-700 bg-slate-950 font-semibold">
                              <td className="p-3 text-cyan-400">Peer Average</td>
                              <td className="p-3 text-slate-500">—</td>
                              <td className="p-3 text-right">{fundamentalAnalysis.peer_comparison.peer_average_metrics.revenue != null ? formatFinancialValue(fundamentalAnalysis.peer_comparison.peer_average_metrics.revenue) : 'N/A'}</td>
                              <td className="p-3 text-right">{formatPercent(fundamentalAnalysis.peer_comparison.peer_average_metrics.revenue_growth_percent)}</td>
                              <td className="p-3 text-right">{fundamentalAnalysis.peer_comparison.peer_average_metrics.net_profit != null ? formatFinancialValue(fundamentalAnalysis.peer_comparison.peer_average_metrics.net_profit) : 'N/A'}</td>
                              <td className="p-3 text-right">{formatPercent(fundamentalAnalysis.peer_comparison.peer_average_metrics.profit_margin_percent)}</td>
                              <td className="p-3 text-right">{fundamentalAnalysis.peer_comparison.peer_average_metrics.eps ?? 'N/A'}</td>
                              <td className="p-3 text-right">{formatPercent(fundamentalAnalysis.peer_comparison.peer_average_metrics.return_on_equity_percent)}</td>
                              <td className="p-3 text-right">{formatPercent(fundamentalAnalysis.peer_comparison.peer_average_metrics.return_on_assets_percent)}</td>
                              <td className="p-3 text-right">
                                {formatRatio(
                                  fundamentalAnalysis.peer_comparison.peer_average_metrics.debt_to_equity_ratio ??
                                  fundamentalAnalysis.peer_comparison.peer_average_metrics.debt_to_equity_percent
                                )}
                              </td>
                              <td className="p-3 text-right">{fundamentalAnalysis.peer_comparison.peer_average_metrics.pe_ratio ?? 'N/A'}</td>
                              <td className="p-3 text-right">{fundamentalAnalysis.peer_comparison.peer_average_metrics.pb_ratio ?? 'N/A'}</td>
                              <td className="p-3 text-right">{fundamentalAnalysis.peer_comparison.peer_average_metrics.operating_cash_flow != null ? formatFinancialValue(fundamentalAnalysis.peer_comparison.peer_average_metrics.operating_cash_flow) : 'N/A'}</td>
                              <td className="p-3 text-right">{fundamentalAnalysis.peer_comparison.peer_average_metrics.free_cash_flow != null ? formatFinancialValue(fundamentalAnalysis.peer_comparison.peer_average_metrics.free_cash_flow) : 'N/A'}</td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>

                    {(() => {
                      const peerChartRows = [
                        {
                          ticker: fundamentalAnalysis.symbol,
                          pe: Number(fundamentalAnalysis.peer_comparison.company_metrics?.pe_ratio ?? 0),
                          pb: Number(fundamentalAnalysis.peer_comparison.company_metrics?.pb_ratio ?? 0),
                          roe: Number(fundamentalAnalysis.peer_comparison.company_metrics?.return_on_equity_percent ?? 0),
                          margin: Number(fundamentalAnalysis.peer_comparison.company_metrics?.profit_margin_percent ?? 0),
                          growth: Number(fundamentalAnalysis.peer_comparison.company_metrics?.revenue_growth_percent ?? 0),
                        },
                        ...(fundamentalAnalysis.peer_comparison.peers || []).map((peer) => ({
                          ticker: peer.symbol,
                          pe: Number(peer.metrics?.pe_ratio ?? 0),
                          pb: Number(peer.metrics?.pb_ratio ?? 0),
                          roe: Number(peer.metrics?.return_on_equity_percent ?? 0),
                          margin: Number(peer.metrics?.profit_margin_percent ?? 0),
                          growth: Number(peer.metrics?.revenue_growth_percent ?? 0),
                        })),
                      ]
                      return (
                        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                              Valuation Comparison (P/E &amp; P/B)
                            </h4>
                            <ResponsiveContainer width="100%" height={220}>
                              <BarChart data={peerChartRows}>
                                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                                <XAxis dataKey="ticker" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                                <Tooltip contentStyle={{ backgroundColor: 'var(--tooltip-bg)', borderColor: 'var(--tooltip-border)', color: 'var(--tooltip-text)' }} />
                                <Legend />
                                <Bar dataKey="pe" name="P/E" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="pb" name="P/B" fill="#a855f7" radius={[4, 4, 0, 0]} />
                              </BarChart>
                            </ResponsiveContainer>
                          </div>
                          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                              Profitability &amp; Growth (ROE, Margin, Rev Growth %)
                            </h4>
                            <ResponsiveContainer width="100%" height={220}>
                              <BarChart data={peerChartRows}>
                                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                                <XAxis dataKey="ticker" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                                <Tooltip contentStyle={{ backgroundColor: 'var(--tooltip-bg)', borderColor: 'var(--tooltip-border)', color: 'var(--tooltip-text)' }} />
                                <Legend />
                                <Bar dataKey="roe" name="ROE (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="margin" name="Profit Margin (%)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                                <Bar dataKey="growth" name="Rev Growth (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                              </BarChart>
                            </ResponsiveContainer>
                          </div>
                        </div>
                      )
                    })()}
                  </div>
                ) : (
                  <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-4 text-sm text-slate-300">
                    {fundamentalAnalysis.peer_comparison?.message ||
                      'Comparable company data is currently unavailable.'}
                  </div>
                )}
              </div>

              {/* Data quality and source */}
              <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 border-t border-slate-800 pt-5">
                <div>
                  <h3 className="font-semibold">Data Quality</h3>
                  {(fundamentalAnalysis.data_quality?.missing_information || []).length === 0 ? (
                    <p className="text-sm text-emerald-400 mt-2">
                      No missing fundamental metrics were detected.
                    </p>
                  ) : (
                    <ul className="text-sm text-amber-400 mt-2 list-disc list-inside">
                      {fundamentalAnalysis.data_quality.missing_information.map((item) => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  )}
                </div>
                <p className="text-xs text-slate-500">
                  Source: {fundamentalAnalysis.metadata?.source || 'Yahoo Finance'}
                  {fundamentalAnalysis.metadata?.retrieved_at
                    ? ` · Retrieved ${new Date(fundamentalAnalysis.metadata.retrieved_at).toLocaleString()}`
                    : ''}
                </p>
              </div>
            </>
          )}
        </section>
        </>
        )}

        {activeAgent === 'risk' && (
        <>
        {/* Risk Analysis Agent */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-5">
            <div>
              <h2 className="text-xl font-semibold">Risk Analysis Agent</h2>
              <p className="text-sm text-slate-400 mt-1">
                Volatility, drawdown, Value at Risk, financial risks and data quality
              </p>
            </div>
            <button
              onClick={fetchRiskAnalysis}
              disabled={riskLoading || !token}
              className="flex items-center gap-2 bg-rose-500 text-white px-4 py-2.5 rounded-lg font-semibold hover:bg-rose-400 disabled:opacity-50"
            >
              <RefreshCw size={16} className={riskLoading ? 'animate-spin' : ''} />
              {riskLoading ? 'Running Risk Agent...' : 'Run Risk Analysis'}
            </button>
          </div>

          {riskError && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300 mb-4">
              {riskError}
            </div>
          )}

          {riskLoading ? (
            <p className="text-slate-400 py-8 text-center">Calculating risk metrics...</p>
          ) : !riskAnalysis ? (
            <p className="text-slate-400 py-6 text-center">
              Risk analysis has not been run yet. Click "Run Risk Analysis".
            </p>
          ) : (
            <>
              {(() => {
                const metrics = riskAnalysis.risk_metrics || riskAnalysis.metrics || riskAnalysis
                const score = riskAnalysis.composite_risk_score ?? riskAnalysis.risk_score ?? metrics.composite_risk_score
                const reliability = riskAnalysis.reliability_score ?? riskAnalysis.data_reliability_score
                const observations = riskAnalysis.risk_observations || riskAnalysis.observations || riskAnalysis.risk_summary || []
                const scenarios = riskAnalysis.alternative_scenarios || riskAnalysis.scenarios || []
                const limitations = riskAnalysis.uncertainty_and_limitations || riskAnalysis.limitations || []
                const observationList = Array.isArray(observations) ? observations : [observations]
                const scenarioList = Array.isArray(scenarios) ? scenarios : Object.entries(scenarios).map(([name, value]) => ({ name, ...((typeof value === 'object' && value) || { description: String(value) }) }))
                const limitationList = Array.isArray(limitations) ? limitations : [limitations]
                const cards = [
                  ['Composite Risk Score', score == null ? 'N/A' : `${Number(score).toFixed(1)} / 100`],
                  ['Annualized Volatility', metrics.annualized_volatility_percent ?? metrics.annualized_volatility ?? 'N/A'],
                  ['Maximum Drawdown', metrics.max_drawdown_percent ?? metrics.maximum_drawdown ?? 'N/A'],
                  ['Current Drawdown', metrics.current_drawdown_percent ?? metrics.current_drawdown ?? 'N/A'],
                  ['Value at Risk (95%)', metrics.var_95_percent ?? metrics.var_95 ?? 'N/A'],
                  ['Beta', metrics.beta ?? 'N/A'],
                  ['Reliability Score', reliability == null ? 'N/A' : `${Number(reliability).toFixed(1)} / 100`],
                  ['Risk Classification', riskAnalysis.risk_classification || riskAnalysis.risk_level || 'N/A'],
                ]
                return (
                  <>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
                      {cards.map(([label, value]) => (
                        <div key={label} className="bg-slate-950 border border-slate-800 rounded-lg p-4">
                          <p className="text-xs text-slate-400">{label}</p>
                          <p className="text-lg font-bold text-white mt-2">
                            {typeof value === 'number' ? Number(value).toFixed(2) : String(value)}
                          </p>
                        </div>
                      ))}
                    </div>

                    {observationList.length > 0 && (
                      <div className="mb-5">
                        <h3 className="font-semibold mb-3">Risk Observations</h3>
                        <div className="space-y-2">
                          {observationList.map((item, index) => (
                            <div key={index} className="bg-slate-950 rounded-lg p-3 text-sm text-slate-300">
                              {typeof item === 'string' ? item : item.description || item.message || item.observation || JSON.stringify(item)}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {scenarioList.length > 0 && (
                      <div className="mb-5">
                        <h3 className="font-semibold mb-3">Alternative Scenarios</h3>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          {scenarioList.map((item, index) => (
                            <div key={index} className="bg-slate-950 rounded-lg p-4">
                              <p className="font-semibold text-cyan-300">{item.name || item.scenario || `Scenario ${index + 1}`}</p>
                              <p className="text-sm text-slate-300 mt-2">{item.description || item.outcome || item.analysis || JSON.stringify(item)}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {limitationList.length > 0 && (
                      <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-4">
                        <h3 className="font-semibold text-amber-300 mb-2">Uncertainty and Limitations</h3>
                        <ul className="list-disc list-inside text-sm text-slate-300 space-y-1">
                          {limitationList.map((item, index) => (
                            <li key={index}>{typeof item === 'string' ? item : item.description || item.message || JSON.stringify(item)}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {riskAnalysis.metadata?.retrieved_at && (
                      <p className="text-xs text-slate-500 mt-4">
                        Retrieved {new Date(riskAnalysis.metadata.retrieved_at).toLocaleString()}
                      </p>
                    )}
                  </>
                )
              })()}
            </>
          )}
        </section>

        </>
        )}

        {/* Integrated HAR-RV Volatility Section inside Risk Analysis */}
        {activeAgent === 'risk' && (
          <section className="mb-8 rounded-2xl border border-slate-800 bg-slate-900 p-5 md:p-7">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.18em] text-cyan-300">Volatility specialist</p>
                <h2 className="mt-1 text-2xl font-bold text-white">HAR-RV Volatility Analysis</h2>
                <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">
                  Estimates how much the stock may fluctuate over the next five trading days. This is a measure of movement,
                  not a prediction of whether the share price will go up or down.
                </p>
              </div>
              <button onClick={runSupervisingAgent} disabled={supervisorLoading || !token}
                className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-50">
                <RefreshCw size={16} className={supervisorLoading ? 'animate-spin' : ''} />
                {supervisorLoading ? 'Running research…' : 'Run / Refresh analysis'}
              </button>
            </div>
            {(() => {
              const report = supervisorResult?.final_report && typeof supervisorResult.final_report === 'object'
                ? supervisorResult.final_report
                : supervisorResult?.report && typeof supervisorResult.report === 'object'
                  ? supervisorResult.report : supervisorResult || {}
              const rv = report.har_rv_volatility_analysis || report.har_rv_analysis || {}
              const status = report.agent_statuses?.har_rv_volatility?.status || rv.status
              const volatility = rv.annualized_volatility_percent
              const variance = rv.forecast_daily_variance_average
              const metric = (label, value, help) => (
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
                  <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
                  <p className="mt-2 text-2xl font-bold text-white">{value == null ? 'Not available' : value}</p>
                  <p className="mt-2 text-xs leading-5 text-slate-500">{help}</p>
                </div>
              )
              return Object.keys(rv).length ? (
                <div className="mt-6">
                  <div className="mb-4 flex flex-wrap items-center gap-2">
                    <span className={`rounded-full px-3 py-1 text-xs font-semibold ${status === 'success' ? 'bg-emerald-500/10 text-emerald-300' : 'bg-amber-500/10 text-amber-300'}`}>
                      {status === 'success' ? 'Analysis completed' : status || 'Result returned'}
                    </span>
                    <span className="text-xs text-slate-500">Latest input: {rv.latest_data_date || 'Not supplied'} · Horizon: {rv.forecast_horizon_days || 5} trading days</span>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                    {metric('Annualized volatility', volatility == null ? null : `${Number(volatility).toFixed(2)}%`, 'An annualized estimate of how widely returns may fluctuate. Higher values mean larger price swings are possible.')}
                    {metric('Forecast daily variance', variance == null ? null : Number(variance).toFixed(8), 'The model’s estimated average daily squared return over the next five trading days.')}
                    {metric('Forecast horizon', `${rv.forecast_horizon_days || 5} trading days`, 'The period covered by this volatility estimate.')}
                  </div>
                  <div className="mt-5 rounded-xl border border-slate-800 p-4">
                    <h3 className="font-semibold text-white">What do the model inputs mean?</h3>
                    <div className="mt-3 grid gap-3 md:grid-cols-3">
                      {Object.entries(rv.features || {}).map(([key, value]) => (
                        <div key={key} className="rounded-lg bg-slate-950 p-3">
                          <p className="text-sm font-medium text-cyan-300">{key.replaceAll('_', ' ')}</p>
                          <p className="mt-1 text-sm text-white">{Number(value).toFixed(8)}</p>
                          <p className="mt-1 text-xs text-slate-500">{key === 'RV_Daily' ? 'Most recent daily movement measure.' : key === 'RV_Weekly' ? 'Average daily variance over the latest five observations.' : 'Average daily variance over the latest 22 observations.'}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="mt-4 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs leading-5 text-amber-200">
                    <strong className="text-amber-300">DISCLAIMER:</strong> Future stock prices and volatility forecasts displayed here are model-generated predictions, not actual market prices. These estimates are uncertain and are not guaranteed. Actual market prices may differ significantly. ({rv.note || 'Volatility is not a directional price forecast.'})
                  </div>
                </div>
              ) : (
                <div className="mt-6 rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-6 text-center">
                  <p className="font-medium text-white">HAR-RV results are not loaded yet.</p>
                  <p className="mt-2 text-sm text-slate-400">Run Full Research to execute the volatility agent and display its model output here.</p>
                  {supervisorError && <p className="mt-3 text-sm text-rose-300">{supervisorError}</p>}
                </div>
              )
            })()}
          </section>
        )}

        {/* Unified Multi-Agent Research Report */}
        <section id="supervisor-report" className={`bg-slate-900 border border-slate-800 rounded-xl p-5 md:p-7 mb-8 ${activeAgent === 'supervisor' ? 'ring-1 ring-violet-400' : ''}`}>
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
            <div>
              <h2 className="text-xl font-semibold">Five-Agent Consolidated Research</h2>
              <p className="text-sm text-slate-400 mt-1">A coordinated view from the Supervisor Agent combining Fundamental (incl. ML &amp; Price Forecast), Technical, Risk (incl. HAR-RV Volatility), and News &amp; Sentiment agents.</p>
            </div>
            <button onClick={runSupervisingAgent} disabled={supervisorLoading || !token}
              className="flex items-center gap-2 bg-violet-500 text-white px-4 py-2.5 rounded-lg font-semibold hover:bg-violet-400 disabled:opacity-50">
              <Activity size={16} className={supervisorLoading ? 'animate-pulse' : ''} />
              {supervisorLoading ? 'Running Research...' : supervisorResult ? 'Refresh Full Research' : 'Run Full Research'}
            </button>
          </div>

          {supervisorError && <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300 mb-4">{supervisorError}</div>}
          {supervisorLoading && <div className="rounded-lg bg-slate-950 p-8 text-center"><RefreshCw className="animate-spin text-violet-400 mx-auto mb-3" size={28} /><p className="text-slate-200">Supervisor is coordinating the research agents. This may take some time...</p></div>}
          {!supervisorLoading && !supervisorResult && !supervisorError && <p className="text-slate-400 py-8 text-center">Run Full Research to generate a consolidated report for {symbol}.</p>}

          {supervisorResult && (() => {
            const report = supervisorResult.final_report && typeof supervisorResult.final_report === 'object'
              ? supervisorResult.final_report
              : supervisorResult.report && typeof supervisorResult.report === 'object'
                ? supervisorResult.report : supervisorResult
            const fundamental = report.fundamental_analysis || {}
            const fundamentalMl = report.fundamental_ml_analysis || {}
            const technical = report.technical_analysis || {}
            const news = report.news_sentiment_analysis || {}
            const risk = report.risk_analysis || {}
            const validation = report.validation || {}
            const conflicts = report.conflicting_findings || report.conflicts || []
            const errors = report.agent_errors || {}
            const articles = Array.isArray(news.articles) ? news.articles : Array.isArray(news.news) ? news.news : []
            const indicators = technical.indicators || {}
            const conditions = Array.isArray(technical.technical_conditions) ? technical.technical_conditions : Array.isArray(technical.conditions) ? technical.conditions : []
            const riskMetrics = risk.risk_metrics || risk.metrics || risk
            const riskClass = risk.risk_classification || {}
            const companyArticleCount = news.company_specific_article_count ?? articles.filter(a => a?.relevance === 'company_specific').length
            const cards = [
              ['Fundamental', validation.fundamental_available ?? Boolean(report.fundamental_analysis)],
              ['Fundamental ML', Object.keys(fundamentalMl).length > 0],
              ['Technical', validation.technical_available ?? Boolean(report.technical_analysis)],
              ['News Sentiment', validation.news_sentiment_available ?? articles.length > 0],
              ['Risk', validation.risk_available ?? Boolean(report.risk_analysis)],
              ['HAR-RV Volatility', report.agent_statuses?.har_rv_volatility?.status === 'success' || Boolean(report.har_rv_volatility_analysis)],
            ]
            const metric = (label, value) => <div key={label} className="rounded-lg border border-slate-800 bg-slate-900 p-3"><p className="text-xs text-slate-400">{label}</p><p className="mt-2 text-sm font-semibold text-white break-words">{value === null || value === undefined || value === '' ? 'N/A' : typeof value === 'number' ? Number(value).toLocaleString('en-IN', { maximumFractionDigits: 2 }) : String(value)}</p></div>
            const showObject = (obj) => Object.entries(obj || {}).map(([key, value]) => metric(key.replaceAll('_', ' '), typeof value === 'object' && value !== null ? JSON.stringify(value) : value))
            return (
              <div className="space-y-6">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  {metric('Research Status', report.status || 'Unknown')}
                  {metric('Available Agents', `${cards.filter(([, ok]) => ok).length} / ${validation.total_agent_count ?? 6}`)}
                  {metric('Symbol', report.symbol || symbol)}
                </div>

                <div>
                  <h3 className="font-semibold mb-3">Agent Execution Status</h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6 gap-3">
                    {cards.map(([name, available]) => <div key={name} className="rounded-lg bg-slate-950 border border-slate-800 p-4"><div className="flex justify-between gap-2"><span className="text-sm font-medium">{name}</span><span className={available ? 'text-xs text-emerald-400' : 'text-xs text-amber-400'}>{available ? 'Available' : 'Unavailable'}</span></div></div>)}
                  </div>
                </div>

                {activeAgent === 'fundamental' && (
                  <>
                <div className="rounded-lg bg-slate-950 border border-slate-800 p-5">
                  <h3 className="font-semibold text-cyan-300 mb-3">1. Fundamental Analysis</h3>
                  {Object.keys(fundamental).length ? <>
                    <p className="text-sm text-slate-300 mb-3">{fundamental.company_name || fundamental.symbol || report.symbol}{fundamental.sector ? ` · ${fundamental.sector}` : ''}{fundamental.industry ? ` · ${fundamental.industry}` : ''}</p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
                      {metric('Revenue Growth', fundamental.revenue_earnings?.revenue_growth_percent == null ? 'N/A' : `${fundamental.revenue_earnings.revenue_growth_percent}%`)}
                      {metric('Earnings Growth', fundamental.revenue_earnings?.earnings_growth_percent == null ? 'N/A' : `${fundamental.revenue_earnings.earnings_growth_percent}%`)}
                      {metric('Profit Margin', fundamental.profitability?.profit_margin_percent == null ? 'N/A' : `${fundamental.profitability.profit_margin_percent}%`)}
                      {metric('Return on Equity', fundamental.profitability?.return_on_equity_percent == null ? 'N/A' : `${fundamental.profitability.return_on_equity_percent}%`)}
                      {metric(
                        'Debt to Equity',
                        fundamental.financial_stability?.debt_to_equity_ratio ??
                        fundamental.financial_stability?.debt_to_equity_percent
                      )}
                      {metric('P/E Ratio', fundamental.valuation?.pe_ratio)}
                      {metric('P/B Ratio', fundamental.valuation?.pb_ratio)}
                      {metric('Net Income', fundamental.profitability?.net_income == null ? 'N/A' : formatFinancialValue(fundamental.profitability.net_income))}
                    </div>
                  </> : <p className="text-sm text-slate-400">Fundamental analysis unavailable.</p>}
                </div>
                <div className="rounded-lg bg-slate-950 border border-slate-800 p-5 mt-4">
                  <h3 className="font-semibold text-violet-300 mb-3">1B. Fundamental ML Strength Prediction (Integrated)</h3>
                  {Object.keys(fundamentalMl).length ? <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
                    {metric('Status', fundamentalMl.status)}{metric('Prediction', fundamentalMl.prediction?.category ?? fundamentalMl.prediction ?? fundamentalMl.predicted_class ?? fundamentalMl.label)}{metric('Class Probability', fundamentalMl.confidence ?? fundamentalMl.confidence_score)}{metric('Model', fundamentalMl.model_information?.model_name ?? fundamentalMl.model_name ?? fundamentalMl.model)}
                    {fundamentalMl.reason && <p className="sm:col-span-2 text-sm text-amber-300">{String(fundamentalMl.reason)}</p>}
                  </div> : <p className="text-sm text-slate-400">No supplemental fundamental ML result was returned.</p>}
                  <p className="text-xs text-slate-500 mt-3">Note: Fundamental Strength Classification is distinct from ML Stock Price Forecasting. Class probability reflects confidence, not historical accuracy.</p>
                </div>
                  </>
                )}

                {activeAgent === 'technical' && (
                  <>
                <div className="rounded-lg bg-slate-950 border border-slate-800 p-5">
                  <h3 className="font-semibold text-violet-300 mb-3">3. Technical Analysis</h3>
                  {Object.keys(technical).length ? <>
                    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">{showObject(indicators)}</div>
                    {conditions.length > 0 && <div className="mt-4 space-y-2"><h4 className="text-sm font-semibold">Technical Conditions</h4>{conditions.map((item, i) => <div key={i} className="rounded-lg border border-slate-800 p-3"><p className="text-sm font-medium">{item.name || item.indicator || item.status || `Condition ${i + 1}`}</p><p className="text-sm text-slate-400 mt-1">{item.description || item.message || JSON.stringify(item)}</p></div>)}</div>}
                  </> : <p className="text-sm text-slate-400">Technical analysis unavailable.</p>}
                </div>
                  </>
                )}

                {activeAgent === 'news' && (
                  <>
                <div className="rounded-lg bg-slate-950 border border-slate-800 p-5">
                  <h3 className="font-semibold text-amber-300 mb-3">4. News Sentiment Analysis</h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3 mb-4">
                    {metric('Overall Sentiment', news.overall_sentiment)}{metric('Articles Retrieved', news.article_count ?? articles.length)}{metric('Company-Specific Articles', companyArticleCount)}{metric('Company News Available', news.company_specific_news_available === true ? 'Yes' : news.company_specific_news_available === false ? 'No' : 'Unknown')}
                  </div>
                  {articles.length ? <div className="space-y-3">{articles.map((article, i) => <article key={article.url || article.link || i} className="rounded-lg border border-slate-800 p-4"><div className="flex flex-wrap gap-2 mb-2"><span className="text-xs text-cyan-300">{article.relevance || 'News'}</span>{article.sentiment && <span className="text-xs text-slate-400">Sentiment: {article.sentiment}</span>}{article.source && <span className="text-xs text-slate-500">{article.source}</span>}</div><p className="text-sm font-medium">{article.title || 'Untitled article'}</p>{article.summary && <p className="text-sm text-slate-400 mt-2">{article.summary}</p>}<div className="flex justify-between gap-3 mt-3"><span className="text-xs text-slate-500">{article.published_at || article.published || article.date || ''}</span>{(article.url || article.link) && <a href={article.url || article.link} target="_blank" rel="noreferrer" className="text-xs text-cyan-400">Read article</a>}</div></article>)}</div> : <p className="text-sm text-slate-400">No news articles were included in this report.</p>}
                </div>
                  </>
                )}

                {activeAgent === 'risk' && (
                  <>
                <div className="rounded-lg bg-slate-950 border border-slate-800 p-5">
                  <h3 className="font-semibold text-rose-300 mb-3">5. Risk Analysis</h3>
                  {Object.keys(risk).length ? <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
                    {metric('Risk Classification', riskClass.level ?? risk.risk_level ?? risk.risk_classification)}{metric('Composite Risk Score', riskClass.composite_score ?? risk.composite_risk_score ?? risk.risk_score)}{metric('Annualized Volatility', riskMetrics.annualized_volatility_percent ?? riskMetrics.annualized_volatility)}{metric('Maximum Drawdown', riskMetrics.maximum_drawdown_percent ?? riskMetrics.max_drawdown_percent ?? riskMetrics.maximum_drawdown)}{metric('Daily VaR (95%)', riskMetrics.daily_var_95_percent ?? riskMetrics.var_95_percent ?? riskMetrics.var_95)}{metric('Beta', riskMetrics.beta)}{metric('Reliability Score', risk.reliability_score ?? risk.data_reliability_score)}
                  </div> : <p className="text-sm text-slate-400">Risk analysis unavailable.</p>}
                </div>
                  </>
                )}

                <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                  <div className="rounded-lg bg-slate-950 border border-slate-800 p-5">
                    <h3 className="font-semibold mb-3">Supervisor Validation</h3>
                    {Object.entries(validation.agent_availability || { fundamental: validation.fundamental_available, technical: validation.technical_available, news_sentiment: validation.news_sentiment_available, risk: validation.risk_available }).map(([name, ok]) => <div key={name} className="flex justify-between gap-3 text-sm py-1"><span className="text-slate-300 capitalize">{name.replaceAll('_', ' ')}</span><span className={ok ? 'text-emerald-400' : 'text-amber-400'}>{ok ? 'Available' : 'Unavailable'}</span></div>)}
                    <p className="text-sm text-slate-400 border-t border-slate-800 mt-3 pt-3">Company-specific news: <span className={validation.company_specific_news_available ? 'text-emerald-400' : 'text-amber-400'}>{validation.company_specific_news_available ? 'Available' : 'Not confirmed by supervisor'}</span></p>
                    <p className="text-sm text-slate-400 mt-1">Article count: {validation.news_article_count ?? news.article_count ?? articles.length}</p>
                  </div>
                  <div className="rounded-lg bg-slate-950 border border-slate-800 p-5">
                    <h3 className="font-semibold mb-3">Cross-Agent Conflicts</h3>
                    {Array.isArray(conflicts) && conflicts.length ? conflicts.map((item, i) => <div key={i} className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 mb-2"><p className="text-sm font-medium text-amber-300">{item.type || `Conflict ${i + 1}`}</p><p className="text-sm text-slate-300 mt-1">{item.description || JSON.stringify(item)}</p></div>) : <p className="text-sm text-slate-400">No cross-agent conflicts were reported.</p>}
                  </div>
                </div>

                {Object.keys(errors).length > 0 && <div className="rounded-lg border border-red-500/20 bg-red-500/5 p-5"><h3 className="font-semibold text-red-300 mb-2">Agent Errors</h3>{Object.entries(errors).map(([name, message]) => <p key={name} className="text-sm text-red-200 mt-1"><strong>{name}:</strong> {String(message)}</p>)}</div>}
                {Array.isArray(report.limitations) && report.limitations.length > 0 && <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-5"><h3 className="font-semibold text-amber-300 mb-2">Research Limitations</h3><ul className="list-disc list-inside text-sm text-slate-300 space-y-1">{report.limitations.map((item, i) => <li key={i}>{typeof item === 'string' ? item : JSON.stringify(item)}</li>)}</ul></div>}
                <details className="rounded-lg border border-slate-800 bg-slate-950 p-4"><summary className="cursor-pointer text-sm font-semibold text-slate-300">View complete raw research report</summary><pre className="mt-4 max-h-96 overflow-auto whitespace-pre-wrap break-words text-xs text-slate-400">{JSON.stringify(report, null, 2)}</pre></details>
              </div>
            )
          })()}
        </section>

        {/* Footer */}
        <footer className="border-t border-slate-800 pt-6 text-sm text-slate-500 flex flex-col sm:flex-row justify-between gap-3">

          <span>
            Multi-Agent Stock Research Analyst
          </span>

          <span>
            Data provided by Yahoo Finance through your backend
          </span>

        </footer>

      </main>
    </div>
  )
}

export default StockDetails
