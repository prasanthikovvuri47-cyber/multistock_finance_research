import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  ArrowLeft,
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  Info,
  TrendingUp,
} from 'lucide-react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from 'recharts'
import api from '../services/api'
import AgentStatusBadge from '../components/AgentStatusBadge'
import {
  AGENT_LIST,
  fmtDate,
  fmtNumber,
  fmtPercent,
  fmtPlain,
} from '../utils/formatters'

function MetricCard({ label, value, subtext }) {
  return (
    <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
      <p className="text-xs uppercase tracking-wider text-slate-400">{label}</p>
      <p className="text-xl font-semibold text-white mt-1.5">{value}</p>
      {subtext && <p className="text-xs text-slate-500 mt-1">{subtext}</p>}
    </div>
  )
}

function UnavailableBanner({ status, reason }) {
  const isFailed = String(status).toLowerCase() === 'failed'
  return (
    <div
      className={`rounded-xl border p-5 flex items-start gap-3 ${
        isFailed
          ? 'bg-red-950/30 border-red-500/30 text-red-200'
          : 'bg-amber-950/30 border-amber-500/30 text-amber-200'
      }`}
    >
      <AlertTriangle className="shrink-0 mt-0.5" size={20} />
      <div>
        <h3 className="font-semibold text-sm">
          {isFailed ? 'Agent Execution Failed' : 'Agent Data Unavailable'}
        </h3>
        <p className="text-sm opacity-90 mt-1">
          {reason || 'No verified output was produced for this agent in the current research task.'}
        </p>
      </div>
    </div>
  )
}

function FundamentalView({ agent }) {
  const m = agent.metrics || {}
  const hist = Array.isArray(agent.historical_financials) ? agent.historical_financials : []
  const peers = agent.peer_comparison?.peers || []

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Revenue" value={fmtNumber(m.revenue)} />
        <MetricCard label="Revenue Growth" value={fmtPercent(m.revenue_growth_percent)} />
        <MetricCard label="Net Profit" value={fmtNumber(m.net_profit)} />
        <MetricCard label="Profit Growth" value={fmtPercent(m.profit_growth_percent)} />
        <MetricCard label="EPS" value={fmtNumber(m.eps)} />
        <MetricCard label="P/E Ratio" value={fmtNumber(m.pe_ratio)} />
        <MetricCard label="P/B Ratio" value={fmtNumber(m.pb_ratio)} />
        <MetricCard label="ROE / ROA" value={`${fmtPercent(m.roe_percent)} / ${fmtPercent(m.roa_percent)}`} />
        <MetricCard label="Debt-to-Equity" value={fmtNumber(m.debt_to_equity)} />
        <MetricCard label="Operating Margin" value={fmtPercent(m.operating_margin_percent)} />
        <MetricCard label="Profit Margin" value={fmtPercent(m.profit_margin_percent)} />
        <MetricCard label="Free Cash Flow" value={fmtNumber(m.free_cash_flow)} />
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-3">
          Balance Sheet & Cash Flow Summary
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <tbody className="divide-y divide-slate-800">
              <tr>
                <td className="py-2.5 text-slate-400">Total Assets</td>
                <td className="py-2.5 text-white font-medium">{fmtNumber(m.total_assets)}</td>
                <td className="py-2.5 text-slate-400">Total Liabilities</td>
                <td className="py-2.5 text-white font-medium">{fmtNumber(m.total_liabilities)}</td>
              </tr>
              <tr>
                <td className="py-2.5 text-slate-400">Shareholders&apos; Equity</td>
                <td className="py-2.5 text-white font-medium">{fmtNumber(m.shareholders_equity)}</td>
                <td className="py-2.5 text-slate-400">Current Ratio</td>
                <td className="py-2.5 text-white font-medium">{fmtNumber(m.current_ratio)}</td>
              </tr>
              <tr>
                <td className="py-2.5 text-slate-400">Operating Cash Flow</td>
                <td className="py-2.5 text-white font-medium">{fmtNumber(m.operating_cash_flow)}</td>
                <td className="py-2.5 text-slate-400">Free Cash Flow</td>
                <td className="py-2.5 text-white font-medium">{fmtNumber(m.free_cash_flow)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {hist.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            Historical Revenue & Net Income
          </h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={hist}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="period" tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
              <Bar dataKey="revenue" name="Revenue" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="net_income" name="Net Income" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {peers.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-3">
            Peer Comparison
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2">Ticker</th>
                  <th className="py-2">P/E</th>
                  <th className="py-2">P/B</th>
                  <th className="py-2">ROE</th>
                  <th className="py-2">Profit Margin</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {peers.map((p, idx) => (
                  <tr key={idx}>
                    <td className="py-2.5 font-medium text-white">{p.symbol || p.ticker}</td>
                    <td className="py-2.5 text-slate-300">{fmtNumber(p.pe_ratio)}</td>
                    <td className="py-2.5 text-slate-300">{fmtNumber(p.pb_ratio)}</td>
                    <td className="py-2.5 text-slate-300">{fmtPercent(p.return_on_equity_percent)}</td>
                    <td className="py-2.5 text-slate-300">{fmtPercent(p.profit_margin_percent)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

function FundamentalMLView({ agent }) {
  const m = agent.metrics || {}
  const probs = Object.entries(agent.probabilities || {}).map(([name, val]) => ({
    name,
    probability: Number(val),
  }))

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Predicted Class" value={fmtPlain(agent.predicted_class)} />
        <MetricCard label="Class Probability" value={fmtPercent(agent.confidence_score)} />
        <MetricCard label="Model Name" value={fmtPlain(agent.model_name)} subtext={agent.model_version ? `v${agent.model_version}` : undefined} />
        <MetricCard label="Prediction Date" value={fmtDate(agent.prediction_date)} />
        <MetricCard label="Reported Accuracy" value={fmtPercent(m.accuracy)} />
        <MetricCard label="Balanced Accuracy" value={fmtPercent(m.balanced_accuracy)} />
        <MetricCard label="Macro-F1" value={fmtNumber(m.macro_f1, 4)} />
        <MetricCard label="Training Period" value={fmtPlain(agent.training_period)} />
      </div>

      {probs.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            Class Probability Distribution (%)
          </h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={probs}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
              <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
              <Bar dataKey="probability" fill="#22d3ee" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {Array.isArray(agent.limitations) && agent.limitations.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-amber-400 mb-3">
            Model Limitations & Disclosures
          </h3>
          <ul className="space-y-2 text-sm text-slate-300 list-disc pl-5">
            {agent.limitations.map((item, i) => <li key={i}>{item}</li>)}
          </ul>
        </div>
      )}
    </div>
  )
}

function TechnicalView({ agent }) {
  const ind = agent.indicators || {}
  const rows = (agent.historical_data || []).filter((r) => r && r.Close != null)
  const conditions = Array.isArray(agent.conditions) ? agent.conditions : []

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Current Close" value={fmtNumber(ind.close)} />
        <MetricCard label="Trend Direction" value={fmtPlain(agent.trend_direction)} />
        <MetricCard label="Trading Signal" value={fmtPlain(agent.trading_signal)} />
        <MetricCard label="RSI (14)" value={fmtNumber(ind.rsi14)} />
        <MetricCard label="SMA 20 / 50" value={`${fmtNumber(ind.sma20)} / ${fmtNumber(ind.sma50)}`} />
        <MetricCard label="SMA 200" value={fmtNumber(ind.sma200)} />
        <MetricCard label="EMA 20 / 50" value={`${fmtNumber(ind.ema20)} / ${fmtNumber(ind.ema50)}`} />
        <MetricCard label="MACD / Signal" value={`${fmtNumber(ind.macd, 4)} / ${fmtNumber(ind.macd_signal, 4)}`} />
      </div>

      {rows.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            Price & Moving Average Trajectory
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={rows}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="Date" hide />
              <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
              <Line type="monotone" dataKey="Close" stroke="#38bdf8" dot={false} strokeWidth={2} />
              {rows.some((r) => r.SMA20 != null) && (
                <Line type="monotone" dataKey="SMA20" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
              )}
              {rows.some((r) => r.SMA50 != null) && (
                <Line type="monotone" dataKey="SMA50" stroke="#10b981" dot={false} strokeWidth={1.5} />
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {conditions.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-3">
            Technical Conditions
          </h3>
          <div className="divide-y divide-slate-800">
            {conditions.map((c, idx) => (
              <div key={idx} className="py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <p className="font-medium text-white text-sm">{c.indicator || c.name}</p>
                  <p className="text-xs text-slate-400 mt-0.5">{c.description}</p>
                </div>
                <span className="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-cyan-300 self-start sm:self-center">
                  {c.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function NewsView({ agent }) {
  const counts = agent.sentiment_counts || {}
  const chartData = [
    { name: 'Positive', count: counts.positive || 0, color: '#10b981' },
    { name: 'Neutral', count: counts.neutral || 0, color: '#94a3b8' },
    { name: 'Negative', count: counts.negative || 0, color: '#ef4444' },
  ]
  const articles = Array.isArray(agent.articles) ? agent.articles : []

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Overall Sentiment" value={fmtPlain(agent.overall_sentiment)} />
        <MetricCard label="Sentiment Score" value={fmtNumber(agent.overall_sentiment_score, 4)} />
        <MetricCard label="Articles Retrieved" value={fmtNumber(agent.article_count, 0)} />
        <MetricCard label="Scoring Method" value={fmtPlain(agent.method)} />
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
          Sentiment Distribution
        </h3>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
            <YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 11 }} />
            <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
            <Bar dataKey="count" radius={[6, 6, 0, 0]}>
              {chartData.map((entry, idx) => <Cell key={idx} fill={entry.color} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
          Retrieved Headlines
        </h3>
        {articles.length === 0 ? (
          <p className="text-sm text-slate-400">No news headlines were returned by the provider.</p>
        ) : (
          <div className="divide-y divide-slate-800">
            {articles.map((art, i) => (
              <article key={i} className="py-4 flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                <div className="space-y-1">
                  <h4 className="font-medium text-white text-sm">{art.title}</h4>
                  <p className="text-xs text-slate-400">
                    {art.publisher || art.source || 'Source unavailable'} · {fmtDate(art.published_at)}
                  </p>
                  {art.summary && <p className="text-xs text-slate-300 mt-1">{art.summary}</p>}
                </div>
                <div className="flex items-center gap-3 shrink-0">
                  <span className="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-slate-200 capitalize">
                    {art.sentiment} ({fmtNumber(art.sentiment_score, 2)})
                  </span>
                  {art.url && (
                    <a
                      href={art.url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-xs text-cyan-400 hover:text-cyan-300 inline-flex items-center gap-1"
                    >
                      Source <ExternalLink size={12} />
                    </a>
                  )}
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

function RiskView({ agent }) {
  const m = agent.metrics || {}
  const c = agent.classification || {}
  const dd = Array.isArray(agent.drawdown_history) ? agent.drawdown_history : []

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Risk Classification" value={fmtPlain(c.level)} />
        <MetricCard label="Composite Risk Score" value={fmtNumber(c.composite_score)} />
        <MetricCard label="Annualized Volatility" value={fmtPercent(m.annualized_volatility_percent)} />
        <MetricCard label="Beta" value={fmtNumber(m.beta)} />
        <MetricCard label="Maximum Drawdown" value={fmtPercent(m.maximum_drawdown_percent)} />
        <MetricCard label="Current Drawdown" value={fmtPercent(m.current_drawdown_percent)} />
        <MetricCard label="Daily VaR (95%)" value={fmtPercent(m.daily_var_95_percent)} />
        <MetricCard label="20D / 60D Volatility" value={`${fmtPercent(m.rolling_20d_volatility_percent)} / ${fmtPercent(m.rolling_60d_volatility_percent)}`} />
      </div>

      {dd.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            Historical Drawdown (%)
          </h3>
          <ResponsiveContainer width="100%" height={260}>
            <AreaChart data={dd}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="date" hide />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
              <Area type="monotone" dataKey="drawdown_percent" stroke="#ef4444" fill="#ef4444" fillOpacity={0.2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}

      {Array.isArray(agent.limitations) && agent.limitations.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-amber-400 mb-3">
            Risk Limitations
          </h3>
          <ul className="space-y-1.5 text-sm text-slate-300 list-disc pl-5">
            {agent.limitations.map((item, idx) => <li key={idx}>{item}</li>)}
          </ul>
        </div>
      )}
    </div>
  )
}

function HarRvView({ agent }) {
  const f = agent.features || {}
  const chartData = [
    { name: 'Daily RV', value: Number(f.rv_daily || 0) },
    { name: 'Weekly RV', value: Number(f.rv_weekly || 0) },
    { name: 'Monthly RV', value: Number(f.rv_monthly || 0) },
    { name: '5D Forecast Avg', value: Number(agent.forecast_daily_variance_average || 0) },
  ].filter((d) => Number.isFinite(d.value) && d.value > 0)

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Annualized Volatility Forecast" value={fmtPercent(agent.annualized_volatility_percent)} />
        <MetricCard label="Forecast Daily Variance Avg" value={fmtNumber(agent.forecast_daily_variance_average, 6)} />
        <MetricCard label="Forecast Horizon" value={agent.forecast_horizon_days ? `${agent.forecast_horizon_days} days` : 'Data unavailable'} />
        <MetricCard label="Latest Data Date" value={fmtPlain(agent.latest_data_date)} />
        <MetricCard label="Daily RV" value={fmtNumber(f.rv_daily, 6)} />
        <MetricCard label="Weekly RV" value={fmtNumber(f.rv_weekly, 6)} />
        <MetricCard label="Monthly RV" value={fmtNumber(f.rv_monthly, 6)} />
        <MetricCard label="Data Source" value={fmtPlain(agent.data_source)} />
      </div>

      {chartData.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            Realized Variance Components vs Forecast
          </h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
              <Bar dataKey="value" fill="#38bdf8" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  )
}

export default function AgentDetail({ agentKey: propAgentKey }) {
  const { taskId, agentKey: paramAgentKey } = useParams()
  const activeSlug = propAgentKey || paramAgentKey || 'fundamental'

  const [payload, setPayload] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    setLoading(true)
    setError('')
    api
      .get(`/research/${taskId}/agents/${activeSlug}`)
      .then((res) => {
        if (alive) setPayload(res.data)
      })
      .catch((err) => {
        if (alive) {
          setError(err.response?.data?.detail || err.message || 'Unable to load agent analysis.')
        }
      })
      .finally(() => {
        if (alive) setLoading(false)
      })
    return () => {
      alive = false
    }
  }, [taskId, activeSlug])

  if (loading) {
    return (
      <main className="min-h-screen bg-slate-950 text-white p-6 md:p-10">
        <div className="max-w-6xl mx-auto">
          <p className="text-slate-400">Loading specialist agent analysis…</p>
        </div>
      </main>
    )
  }

  if (error) {
    return (
      <main className="min-h-screen bg-slate-950 text-white p-6 md:p-10">
        <div className="max-w-6xl mx-auto space-y-4">
          <Link
            to={`/report/${taskId}`}
            className="inline-flex items-center gap-2 text-sm text-cyan-400 hover:text-cyan-300"
          >
            <ArrowLeft size={16} /> Back to Main Research Report
          </Link>
          <div className="bg-red-950/30 border border-red-500/30 rounded-xl p-5 text-red-200">
            {error}
          </div>
        </div>
      </main>
    )
  }

  const hdr = payload?.header || {}
  const agent = payload?.agent || {}
  const isAvailable = agent.status === 'Completed'

  return (
    <main className="min-h-screen bg-slate-950 text-white p-6 md:p-10">
      <div className="max-w-6xl mx-auto space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <Link
            to={`/report/${taskId}`}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-cyan-300 hover:bg-slate-800 transition"
          >
            <ArrowLeft size={16} /> Back to Main Research Report
          </Link>
          <Link
            to="/dashboard"
            className="text-sm text-slate-400 hover:text-white transition"
          >
            Dashboard
          </Link>
        </div>

        <header className="bg-slate-900 border border-slate-800 rounded-2xl p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <p className="text-xs uppercase tracking-widest text-cyan-400">
              Specialist Agent · Task #{hdr.task_id} · {hdr.market}
            </p>
            <h1 className="text-2xl md:text-3xl font-bold text-white mt-1">
              {agent.title} — {hdr.company_name} ({hdr.ticker})
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Period: {hdr.requested_period} · Generated: {fmtDate(hdr.generated_at)}
            </p>
          </div>
          <div className="flex items-center gap-3">
            <AgentStatusBadge status={agent.status} />
          </div>
        </header>

        {/* Quick Agent Navigation Bar */}
        <nav className="flex flex-wrap gap-2" aria-label="Switch research agent">
          {AGENT_LIST.map((item) => {
            const current = item.routeSlug === activeSlug
            return (
              <Link
                key={item.key}
                to={`/research/${taskId}/agents/${item.routeSlug}`}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                  current
                    ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                    : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-white hover:border-slate-700'
                }`}
              >
                {item.title}
              </Link>
            )
          })}
        </nav>

        {/* Interpretation Banner */}
        <section className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 flex items-start gap-3">
          {isAvailable ? (
            <CheckCircle2 className="text-emerald-400 shrink-0 mt-0.5" size={18} />
          ) : (
            <Info className="text-amber-400 shrink-0 mt-0.5" size={18} />
          )}
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Agent Interpretation
            </h2>
            <p className="text-sm text-slate-200 mt-1">
              {agent.interpretation || 'Data unavailable.'}
            </p>
          </div>
        </section>

        {!isAvailable ? (
          <UnavailableBanner status={agent.status} reason={agent.reason} />
        ) : activeSlug === 'fundamental' ? (
          <FundamentalView agent={agent} />
        ) : activeSlug === 'fundamental-ml' ? (
          <FundamentalMLView agent={agent} />
        ) : activeSlug === 'technical' ? (
          <TechnicalView agent={agent} />
        ) : activeSlug === 'news' ? (
          <NewsView agent={agent} />
        ) : activeSlug === 'risk' ? (
          <RiskView agent={agent} />
        ) : activeSlug === 'har-rv' ? (
          <HarRvView agent={agent} />
        ) : null}
      </div>
    </main>
  )
}
