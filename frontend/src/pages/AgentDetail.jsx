import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  ArrowLeft,
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  Info,
} from 'lucide-react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  AreaChart,
  Area,
  ComposedChart,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  Cell,
} from 'recharts'
import api from '../services/api'
import AgentStatusBadge from '../components/AgentStatusBadge'
import ThemeSelector from '../components/ThemeSelector'
import {
  FIVE_AGENT_LIST,
  fmtDate,
  fmtNumber,
  fmtPercent,
  fmtPlain,
} from '../utils/formatters'

const TOOLTIP_STYLE = {
  backgroundColor: 'var(--tooltip-bg)',
  borderColor: 'var(--tooltip-border)',
  color: 'var(--tooltip-text)',
}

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
  const strengths = Array.isArray(agent.strengths) ? agent.strengths : []
  const concerns = Array.isArray(agent.concerns) ? agent.concerns : []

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
          Financial Health & Cash Flow Overview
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
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
              Revenue Trend
            </h3>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={hist}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="period" tick={{ fill: 'var(--chart-text)', fontSize: 12 }} />
                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="revenue" name="Revenue" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
              Net Profit Trend
            </h3>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={hist}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="period" tick={{ fill: 'var(--chart-text)', fontSize: 12 }} />
                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="net_income" name="Net Income" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {(strengths.length > 0 || concerns.length > 0) && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {strengths.length > 0 && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-emerald-400 mb-3">
                Key Financial Strengths
              </h3>
              <ul className="space-y-2 text-sm text-slate-300 list-disc pl-5">
                {strengths.map((s, i) => <li key={i}>{s}</li>)}
              </ul>
            </div>
          )}
          {concerns.length > 0 && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-amber-400 mb-3">
                Financial Concerns
              </h3>
              <ul className="space-y-2 text-sm text-slate-300 list-disc pl-5">
                {concerns.map((c, i) => <li key={i}>{c}</li>)}
              </ul>
            </div>
          )}
        </div>
      )}

      {peers.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-6">
          <div>
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400">
              Peer Comparison ({agent.peer_comparison?.comparison_basis || 'Comparable industry peers'})
            </h3>
            <p className="text-xs text-slate-400 mt-1">
              Missing values are shown as N/A (never fabricated). Data source: Yahoo Finance.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Company / Ticker</th>
                  <th className="py-2 pr-3">Period / Units</th>
                  <th className="py-2 pr-3">Revenue</th>
                  <th className="py-2 pr-3">Rev Growth</th>
                  <th className="py-2 pr-3">Net Profit</th>
                  <th className="py-2 pr-3">Margin</th>
                  <th className="py-2 pr-3">EPS</th>
                  <th className="py-2 pr-3">P/E</th>
                  <th className="py-2 pr-3">P/B</th>
                  <th className="py-2 pr-3">ROE</th>
                  <th className="py-2 pr-3">ROA</th>
                  <th className="py-2 pr-3">D/E</th>
                  <th className="py-2 pr-3">OCF</th>
                  <th className="py-2">FCF</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {peers.map((p, idx) => {
                  const pm = p.metrics || p
                  return (
                    <tr key={idx}>
                      <td className="py-2.5 pr-3 font-medium text-white">
                        <div>{p.company_name || p.symbol || p.ticker}</div>
                        <div className="text-[11px] text-cyan-400">{p.symbol || p.ticker}</div>
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">
                        <div>{p.financial_period || 'N/A'}</div>
                        <div className="text-[11px] text-slate-500">{p.units || p.currency || 'Reported'}{p.period_note ? ` · ${p.period_note}` : ''}</div>
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.revenue != null ? fmtNumber(pm.revenue) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.revenue_growth_percent != null ? fmtPercent(pm.revenue_growth_percent) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.net_profit != null ? fmtNumber(pm.net_profit) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.profit_margin_percent != null ? fmtPercent(pm.profit_margin_percent) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.eps != null ? fmtNumber(pm.eps) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.pe_ratio != null ? fmtNumber(pm.pe_ratio) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.pb_ratio != null ? fmtNumber(pm.pb_ratio) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.return_on_equity_percent != null ? fmtPercent(pm.return_on_equity_percent) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.return_on_assets_percent != null ? fmtPercent(pm.return_on_assets_percent) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.debt_to_equity_ratio != null ? fmtNumber(pm.debt_to_equity_ratio) : 'N/A'}</td>
                      <td className="py-2.5 pr-3 text-slate-300">{pm.operating_cash_flow != null ? fmtNumber(pm.operating_cash_flow) : 'N/A'}</td>
                      <td className="py-2.5 text-slate-300">{pm.free_cash_flow != null ? fmtNumber(pm.free_cash_flow) : 'N/A'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2">
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                Valuation Comparison (P/E &amp; P/B)
              </h4>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart
                  data={peers.map((p) => {
                    const pm = p.metrics || p
                    return {
                      ticker: p.symbol || p.ticker,
                      pe: pm.pe_ratio != null ? Number(pm.pe_ratio) : 0,
                      pb: pm.pb_ratio != null ? Number(pm.pb_ratio) : 0,
                    }
                  })}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis dataKey="ticker" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                  <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  <Bar dataKey="pe" name="P/E Ratio" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="pb" name="P/B Ratio" fill="#a855f7" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                Profitability &amp; Growth Comparison (ROE, Margin, Rev Growth %)
              </h4>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart
                  data={peers.map((p) => {
                    const pm = p.metrics || p
                    return {
                      ticker: p.symbol || p.ticker,
                      roe: pm.return_on_equity_percent != null ? Number(pm.return_on_equity_percent) : 0,
                      margin: pm.profit_margin_percent != null ? Number(pm.profit_margin_percent) : 0,
                      growth: pm.revenue_growth_percent != null ? Number(pm.revenue_growth_percent) : 0,
                    }
                  })}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis dataKey="ticker" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                  <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  <Bar dataKey="roe" name="ROE (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="margin" name="Profit Margin (%)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="growth" name="Rev Growth (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {agent.ml_prediction && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400">
              Integrated ML Fundamental Strength Prediction
            </h3>
            <AgentStatusBadge status={agent.ml_prediction.status} />
          </div>
          {agent.ml_prediction.status === 'Completed' ? (
            <FundamentalMLView agent={agent.ml_prediction} />
          ) : (
            <p className="text-xs text-slate-400">
              {agent.ml_prediction.reason || 'Fundamental ML strength prediction is unavailable for this task.'}
            </p>
          )}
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

  const perfChart = [
    m.accuracy != null ? { metric: 'Accuracy (%)', value: Number(m.accuracy) } : null,
    m.balanced_accuracy != null ? { metric: 'Balanced Acc (%)', value: Number(m.balanced_accuracy) } : null,
    m.macro_f1 != null ? { metric: 'Macro-F1 (%)', value: Number(m.macro_f1) * (Number(m.macro_f1) <= 1 ? 100 : 1) } : null,
  ].filter(Boolean)

  const perClass = agent.per_class_metrics && typeof agent.per_class_metrics === 'object'
    ? Object.entries(agent.per_class_metrics)
    : []

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-4 text-xs text-slate-300">
        <strong className="text-cyan-400">Model Transparency:</strong> This is a{' '}
        <strong>Fundamental Strength Classification</strong> model — distinct from statistical stock price forecasting.
        Prediction probability reflects class confidence for this company, whereas accuracy / Macro-F1 reflect historical test-set evaluation.
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Predicted Class" value={fmtPlain(agent.predicted_class)} subtext={agent.class_meaning || undefined} />
        <MetricCard label="Prediction Probability" value={fmtPercent(agent.confidence_score)} subtext="Class confidence (not accuracy)" />
        <MetricCard label="Model Name" value={fmtPlain(agent.model_name)} subtext={agent.model_version ? `v${agent.model_version}` : undefined} />
        <MetricCard label="Prediction Date" value={fmtDate(agent.prediction_date)} />
        <MetricCard label="Test Accuracy" value={fmtPercent(m.accuracy)} />
        <MetricCard label="Balanced Accuracy" value={fmtPercent(m.balanced_accuracy)} />
        <MetricCard label="Macro-F1" value={fmtNumber(m.macro_f1, 4)} />
        <MetricCard
          label="Training / Testing Period"
          value={fmtPlain(agent.training_period)}
          subtext={agent.testing_period ? `Test: ${agent.testing_period}` : undefined}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {probs.length > 0 && (
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
              Class Probability Distribution (%)
            </h3>
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={probs}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="name" tick={{ fill: 'var(--chart-text)', fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="probability" name="Probability (%)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {perfChart.length > 0 && (
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
              Reported Model Evaluation Metrics (%)
            </h3>
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={perfChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="metric" tick={{ fill: 'var(--chart-text)', fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="value" name="Score (%)" fill="#10b981" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {perClass.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-3">
            Per-Class Evaluation Metrics
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2">Class</th>
                  <th className="py-2">Precision</th>
                  <th className="py-2">Recall</th>
                  <th className="py-2">F1-Score</th>
                  <th className="py-2">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {perClass.map(([cls, vals]) => (
                  <tr key={cls}>
                    <td className="py-2.5 font-medium text-white">{cls}</td>
                    <td className="py-2.5 text-slate-300">{fmtNumber(vals?.precision, 3)}</td>
                    <td className="py-2.5 text-slate-300">{fmtNumber(vals?.recall, 3)}</td>
                    <td className="py-2.5 text-slate-300">{fmtNumber(vals?.['f1-score'] ?? vals?.f1, 3)}</td>
                    <td className="py-2.5 text-slate-300">{fmtNumber(vals?.support, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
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
  const rows = useMemo(
    () =>
      (agent.historical_data || [])
        .filter((r) => r && r.Close != null)
        .map((r) => ({
          ...r,
          dateLabel: String(r.Date || r.date || '').slice(0, 10),
        })),
    [agent.historical_data]
  )
  const conditions = Array.isArray(agent.conditions) ? agent.conditions : []
  const hasRsi = rows.some((r) => r.RSI14 != null || r.RSI != null)
  const hasMacd = rows.some((r) => r.MACD != null)
  const hasVolume = rows.some((r) => r.Volume != null)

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
        <>
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
              Historical Price & Moving Averages (SMA / EMA)
            </h3>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={rows}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="dateLabel" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                <YAxis domain={['auto', 'auto']} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                <Line type="monotone" dataKey="Close" name="Close" stroke="#38bdf8" dot={false} strokeWidth={2} />
                {rows.some((r) => r.SMA20 != null) && (
                  <Line type="monotone" dataKey="SMA20" name="SMA 20" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
                )}
                {rows.some((r) => r.SMA50 != null) && (
                  <Line type="monotone" dataKey="SMA50" name="SMA 50" stroke="#10b981" dot={false} strokeWidth={1.5} />
                )}
                {rows.some((r) => r.EMA20 != null) && (
                  <Line type="monotone" dataKey="EMA20" name="EMA 20" stroke="#a855f7" dot={false} strokeWidth={1.3} strokeDasharray="4 3" />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {hasRsi && (
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
                <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
                  RSI (14) Momentum Oscillator
                </h3>
                <ResponsiveContainer width="100%" height={240}>
                  <LineChart data={rows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                    <XAxis dataKey="dateLabel" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                    <YAxis domain={[0, 100]} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <ReferenceLine y={70} stroke="#ef4444" strokeDasharray="4 4" label={{ value: 'Overbought (70)', fill: '#ef4444', fontSize: 10 }} />
                    <ReferenceLine y={30} stroke="#10b981" strokeDasharray="4 4" label={{ value: 'Oversold (30)', fill: '#10b981', fontSize: 10 }} />
                    <Line type="monotone" dataKey={rows.some((r) => r.RSI14 != null) ? 'RSI14' : 'RSI'} name="RSI(14)" stroke="#22d3ee" dot={false} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}

            {hasMacd && (
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
                <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
                  MACD & Signal Line
                </h3>
                <ResponsiveContainer width="100%" height={240}>
                  <ComposedChart data={rows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                    <XAxis dataKey="dateLabel" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                    <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                    <ReferenceLine y={0} stroke="var(--chart-grid)" />
                    {rows.some((r) => r.MACD_Histogram != null) && (
                      <Bar dataKey="MACD_Histogram" name="Histogram" fill="#64748b" />
                    )}
                    <Line type="monotone" dataKey="MACD" name="MACD" stroke="#38bdf8" dot={false} strokeWidth={2} />
                    {rows.some((r) => r.MACD_Signal != null) && (
                      <Line type="monotone" dataKey="MACD_Signal" name="Signal" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
                    )}
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {hasVolume && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
                Trading Volume
              </h3>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={rows}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis dataKey="dateLabel" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                  <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Bar dataKey="Volume" name="Volume" fill="#6366f1" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </>
      )}

      {conditions.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-3">
            Technical Conditions & Indicator Signals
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

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-3">
          Indicator Reference Guide
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs text-slate-300">
          <p><strong className="text-white">SMA / EMA:</strong> Moving averages smooth price noise to highlight short-term (20D) and medium/long-term (50D/200D) trend structure.</p>
          <p><strong className="text-white">RSI (14):</strong> Momentum oscillator (0–100). Readings above 70 indicate potentially overbought conditions; below 30 indicate potentially oversold conditions.</p>
          <p><strong className="text-white">MACD:</strong> Trend-following momentum indicator comparing 12-day and 26-day EMAs against a 9-day signal line.</p>
          <p><strong className="text-white">Volume:</strong> Confirms participation behind price moves; elevated volume on breakouts or selloffs signals stronger conviction.</p>
        </div>
      </div>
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
  const articles = useMemo(
    () => (Array.isArray(agent.articles) ? agent.articles : []),
    [agent.articles]
  )

  const trendData = useMemo(() => {
    const byDate = new Map()
    for (const art of articles) {
      const dateStr = String(art.published_at || art.published || art.date || '').slice(0, 10)
      if (!dateStr || dateStr.length < 8) continue
      const score = Number(art.sentiment_score)
      if (!Number.isFinite(score)) continue
      const cur = byDate.get(dateStr) || { date: dateStr, total: 0, count: 0 }
      cur.total += score
      cur.count += 1
      byDate.set(dateStr, cur)
    }
    return Array.from(byDate.values())
      .map((d) => ({ date: d.date, avg_score: Number((d.total / d.count).toFixed(3)), articles: d.count }))
      .sort((a, b) => a.date.localeCompare(b.date))
  }, [articles])

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Overall Sentiment" value={fmtPlain(agent.overall_sentiment)} />
        <MetricCard label="Sentiment Score" value={fmtNumber(agent.overall_sentiment_score, 4)} />
        <MetricCard label="Articles Retrieved" value={fmtNumber(agent.article_count, 0)} />
        <MetricCard label="Scoring Method" value={fmtPlain(agent.method)} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            Sentiment Distribution
          </h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
              <XAxis dataKey="name" tick={{ fill: 'var(--chart-text)', fontSize: 12 }} />
              <YAxis allowDecimals={false} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Bar dataKey="count" name="Articles" radius={[6, 6, 0, 0]}>
                {chartData.map((entry, idx) => <Cell key={idx} fill={entry.color} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {trendData.length > 1 && (
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
              Sentiment Score Trend by Date
            </h3>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={trendData}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="date" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <YAxis domain={[-1, 1]} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <ReferenceLine y={0} stroke="var(--chart-grid)" />
                <Line type="monotone" dataKey="avg_score" name="Avg Sentiment Score" stroke="#22d3ee" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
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
  const rollingVol = Array.isArray(agent.rolling_volatility_history) ? agent.rolling_volatility_history : []
  const returnsHist = Array.isArray(agent.returns_history) ? agent.returns_history : []
  const returnDist = Array.isArray(agent.return_distribution) ? agent.return_distribution : []
  const benchComp = Array.isArray(agent.benchmark_comparison) ? agent.benchmark_comparison : []
  const betaInfo = agent.beta_analysis || {}
  const varInfo = agent.value_at_risk || {}
  const components = Object.entries(agent.risk_components || {}).map(([name, val]) => ({
    component: name.replace(/_/g, ' '),
    score: val?.score != null ? Number(val.score) : 0,
    weight: val?.weight_percent,
  })).filter((x) => Number.isFinite(x.score))

  const varThreshold = varInfo.var_threshold_percent != null
    ? Number(varInfo.var_threshold_percent)
    : m.daily_var_95_percent != null
      ? -Math.abs(Number(m.daily_var_95_percent))
      : null

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-4 text-xs text-slate-300">
        <strong className="text-amber-400">Historical vs Future Risk:</strong> All metrics below quantify{' '}
        <strong>observed historical market risk</strong> as of {fmtPlain(agent.latest_date)}. They do not guarantee future risk or loss limits.
      </div>

      {/* Risk Overview Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Risk Category" value={fmtPlain(c.level)} subtext={c.composite_level ? `Composite: ${c.composite_level} (${fmtNumber(c.composite_score)})` : undefined} />
        <MetricCard label="Annualized Volatility" value={fmtPercent(m.annualized_volatility_percent)} subtext={`20D: ${fmtPercent(m.rolling_20d_volatility_percent)} · 60D: ${fmtPercent(m.rolling_60d_volatility_percent)}`} />
        <MetricCard label="Maximum Drawdown" value={fmtPercent(m.maximum_drawdown_percent)} subtext={`Current: ${fmtPercent(m.current_drawdown_percent)}`} />
        <MetricCard label="Daily VaR (95%)" value={fmtPercent(m.daily_var_95_percent)} subtext={varInfo.method || 'Historical Simulation'} />
        <MetricCard label="CVaR / Expected Shortfall (95%)" value={fmtPercent(m.cvar_95_percent ?? varInfo.cvar_95_percent)} subtext="Mean loss in worst 5% days" />
        <MetricCard label="Beta" value={fmtNumber(m.beta, 3)} subtext={betaInfo.benchmark ? `vs ${betaInfo.benchmark}` : 'Benchmark N/A'} />
        <MetricCard label="Observations" value={fmtNumber(agent.data_quality?.return_observations, 0)} subtext={`Latest: ${fmtPlain(agent.latest_date)}`} />
        <MetricCard label="Data Quality" value={fmtPlain(agent.data_quality?.status)} />
      </div>

      {/* 1. Historical Rolling Volatility & 2. Drawdown Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            1. Historical Rolling Volatility (Annualized %)
          </h3>
          {rollingVol.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={rollingVol}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="date" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                <Line type="monotone" dataKey="vol_20d" name="20-Day Rolling Vol (%)" stroke="#38bdf8" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="vol_60d" name="60-Day Rolling Vol (%)" stroke="#f59e0b" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-xs text-slate-400">Rolling volatility time series is unavailable for this stored task. Run live Risk Analysis to generate it.</p>
          )}
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            2. Historical Drawdown (%) — Max: {fmtPercent(m.maximum_drawdown_percent)}
          </h3>
          {dd.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <AreaChart data={dd}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="date" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                {m.maximum_drawdown_percent != null && (
                  <ReferenceLine y={-Math.abs(Number(m.maximum_drawdown_percent))} stroke="#ef4444" strokeDasharray="4 4" label={{ value: 'Max DD', fill: '#ef4444', fontSize: 10 }} />
                )}
                <Area type="monotone" dataKey="drawdown_percent" name="Drawdown (%)" stroke="#ef4444" fill="#ef4444" fillOpacity={0.2} />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-xs text-slate-400">Drawdown history is unavailable.</p>
          )}
        </div>
      </div>

      {/* 3. Value at Risk Chart & 4. Return Distribution Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-1">
            3. Daily Returns & 95% Value at Risk (VaR) Threshold
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            {varInfo.interpretation || '95% confidence level: worst 5% of observed daily returns fall below the VaR threshold.'}
          </p>
          {returnsHist.length > 0 ? (
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={returnsHist}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="date" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <ReferenceLine y={0} stroke="var(--chart-grid)" />
                {varThreshold != null && (
                  <ReferenceLine y={varThreshold} stroke="#ef4444" strokeDasharray="4 4" label={{ value: `VaR 95% (${varThreshold.toFixed(2)}%)`, fill: '#ef4444', fontSize: 10 }} />
                )}
                <Bar dataKey="return_percent" name="Daily Return (%)" fill="#38bdf8" />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-xs text-slate-400">Daily return series is unavailable for this stored task.</p>
          )}
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            4. Historical Return Distribution (Frequency)
          </h3>
          {returnDist.length > 0 ? (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={returnDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="bin_label" tick={{ fill: 'var(--chart-text)', fontSize: 10 }} interval={2} />
                <YAxis allowDecimals={false} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="count" name="Trading Days" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-xs text-slate-400">Return distribution histogram is unavailable for this stored task.</p>
          )}
        </div>
      </div>

      {/* 5. Benchmark / Risk Comparison & 6. Beta Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            5. Stock vs Benchmark Cumulative Return (%)
          </h3>
          {benchComp.length > 0 ? (
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={benchComp}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis dataKey="date" tick={{ fill: 'var(--chart-text)', fontSize: 11 }} minTickGap={24} />
                <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                <ReferenceLine y={0} stroke="var(--chart-grid)" />
                <Line type="monotone" dataKey="stock_cumulative_percent" name="Stock (%)" stroke="#22d3ee" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="benchmark_cumulative_percent" name={`Benchmark (${betaInfo.benchmark || 'Index'}) (%)`} stroke="#f59e0b" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-xs text-slate-400">Benchmark comparison time series is unavailable for this symbol or stored task.</p>
          )}
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400">
            6. Beta & Risk Component Breakdown
          </h3>
          <div className="grid grid-cols-3 gap-3 text-xs">
            <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-400 block">Beta</span>
              <span className="text-base font-semibold text-white">{fmtNumber(m.beta, 3)}</span>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-400 block">Benchmark</span>
              <span className="text-base font-semibold text-white">{fmtPlain(betaInfo.benchmark)}</span>
            </div>
            <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-400 block">Overlap Days</span>
              <span className="text-base font-semibold text-white">{fmtNumber(betaInfo.observations, 0)}</span>
            </div>
          </div>
          {components.length > 0 && (
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={components} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                <XAxis type="number" domain={[0, 100]} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <YAxis type="category" dataKey="component" width={140} tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="score" name="Risk Score" fill="#f59e0b" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* Risk Explanation & Limitations */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400">
          Quantitative Risk Interpretation & Limitations
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs text-slate-300">
          <p><strong className="text-white">Annualized Volatility:</strong> Measures dispersion of daily returns scaled to 252 trading days. Higher values indicate wider historical price swings.</p>
          <p><strong className="text-white">Maximum Drawdown:</strong> Largest peak-to-trough percentage decline observed in the historical window.</p>
          <p><strong className="text-white">VaR & CVaR (95%):</strong> VaR estimates the 5th-percentile daily loss threshold; CVaR averages losses on days worse than VaR.</p>
          <p><strong className="text-white">Beta:</strong> Historical sensitivity to benchmark returns ({betaInfo.benchmark || 'market index'}). Values above 1.0 indicate higher historical co-movement amplitude.</p>
        </div>
        {Array.isArray(agent.limitations) && agent.limitations.length > 0 && (
          <ul className="space-y-1.5 text-sm text-slate-300 list-disc pl-5 pt-2 border-t border-slate-800">
            {agent.limitations.map((item, idx) => <li key={idx}>{item}</li>)}
          </ul>
        )}
      </div>

      {agent.har_rv_volatility && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400">
              Integrated HAR-RV Volatility Forecast
            </h3>
            <AgentStatusBadge status={agent.har_rv_volatility.status} />
          </div>
          {agent.har_rv_volatility.status === 'Completed' ? (
            <HarRvView agent={agent.har_rv_volatility} />
          ) : (
            <p className="text-xs text-slate-400">
              {agent.har_rv_volatility.reason || 'HAR-RV volatility forecast is unavailable for this task.'}
            </p>
          )}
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
      <div className="rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-4 text-xs text-slate-300">
        <strong className="text-cyan-400">Realized vs Predicted Volatility:</strong> Daily, Weekly, and Monthly RV are{' '}
        <strong>historical realized variance</strong> components. The HAR-RV model uses them to forecast{' '}
        <strong>future {agent.forecast_horizon_days || 5}-day volatility</strong> — this is a volatility forecast, not a stock price direction prediction.
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard label="Forecast Annualized Volatility" value={fmtPercent(agent.annualized_volatility_percent)} />
        <MetricCard label="Forecast Daily Variance Avg" value={fmtNumber(agent.forecast_daily_variance_average, 6)} />
        <MetricCard label="Forecast Horizon" value={agent.forecast_horizon_days ? `${agent.forecast_horizon_days} days` : 'Data unavailable'} />
        <MetricCard label="Latest Data Date" value={fmtPlain(agent.latest_data_date)} />
        <MetricCard label="Historical Daily RV" value={fmtNumber(f.rv_daily, 6)} />
        <MetricCard label="Historical Weekly RV" value={fmtNumber(f.rv_weekly, 6)} />
        <MetricCard label="Historical Monthly RV" value={fmtNumber(f.rv_monthly, 6)} />
        <MetricCard label="Model & Source" value={fmtPlain(agent.model)} subtext={fmtPlain(agent.data_source)} />
      </div>

      {chartData.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-cyan-400 mb-4">
            Historical Realized Variance Components vs 5-Day Forecast
          </h3>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
              <XAxis dataKey="name" tick={{ fill: 'var(--chart-text)', fontSize: 12 }} />
              <YAxis tick={{ fill: 'var(--chart-text)', fontSize: 11 }} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Bar dataKey="value" name="Variance" fill="#38bdf8" radius={[6, 6, 0, 0]} />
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
          <div className="flex items-center gap-4">
            <ThemeSelector compact />
            <Link
              to="/dashboard"
              className="text-sm text-slate-400 hover:text-white transition"
            >
              Dashboard
            </Link>
          </div>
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

        {/* Quick Agent Navigation Bar (5-Agent Specialist Views) */}
        <nav className="flex flex-wrap gap-2" aria-label="Switch research agent">
          {FIVE_AGENT_LIST.map((item) => {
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
