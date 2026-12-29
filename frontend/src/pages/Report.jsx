import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  ArrowLeft,
  ArrowUpRight,
  CheckCircle2,
  Download,
  FileText,
  AlertTriangle,
  RefreshCw,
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

function StatBox({ label, value }) {
  return (
    <div className="bg-slate-950/60 border border-slate-800/80 rounded-lg p-3.5">
      <p className="text-[11px] uppercase tracking-wider text-slate-400">{label}</p>
      <p className="text-base font-semibold text-white mt-1">{value}</p>
    </div>
  )
}

function SectionShell({ id, title, status, agentSlug, taskId, children }) {
  return (
    <section id={id} className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-3">
          <h2 className="text-lg font-semibold text-white">{title}</h2>
          {status && <AgentStatusBadge status={status} />}
        </div>
        {agentSlug && (
          <Link
            to={`/research/${taskId}/agents/${agentSlug}`}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-cyan-400 hover:text-cyan-300 transition"
          >
            Open Specialist Page <ArrowUpRight size={14} />
          </Link>
        )}
      </div>
      {children}
    </section>
  )
}

const reportSections = [
  { id: 'executive_summary', label: 'Executive Summary' },
  { id: 'fundamental', label: '1. Fundamental Analysis', isAgent: true },
  { id: 'fundamental_ml', label: '1B. Fundamental ML Prediction (in Fundamental)', isAgent: true },
  { id: 'technical', label: '2. Technical Analysis', isAgent: true },
  { id: 'risk', label: '3. Risk Analysis', isAgent: true },
  { id: 'har_rv', label: '3B. HAR-RV Volatility Forecast (in Risk)', isAgent: true },
  { id: 'news', label: '4. News & Sentiment Analysis', isAgent: true },
  { id: 'conclusion', label: '5. Supervisor Consolidated Conclusion' },
  { id: 'data_quality', label: 'Data Quality & Limitations' },
]

export default function Report() {
  const { taskId } = useParams()
  const navigate = useNavigate()

  const [report, setReport] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [downloading, setDownloading] = useState('')
  const [downloadMsg, setDownloadMsg] = useState('')
  const [downloadErr, setDownloadErr] = useState('')
  const [selectedSections, setSelectedSections] = useState(() =>
    reportSections.map((section) => section.id)
  )

  useEffect(() => {
    let alive = true
    setLoading(true)
    setError('')
    api
      .get(`/research/${taskId}/normalized`)
      .then((res) => {
        if (alive) setReport(res.data)
      })
      .catch((err) => {
        if (alive) {
          const status = err.response?.status
          if (status === 401) {
            setError('Your session has expired. Please log in again.')
          } else if (status === 403) {
            setError('You do not have permission to view this research report.')
          } else if (status === 404) {
            setError('Research report not found.')
          } else {
            setError(err.response?.data?.detail || err.message || 'Unable to load research report.')
          }
        }
      })
      .finally(() => {
        if (alive) setLoading(false)
      })
    return () => {
      alive = false
    }
  }, [taskId])

  const toggleSection = (sectionId) => {
    setSelectedSections((prev) =>
      prev.includes(sectionId)
        ? prev.filter((id) => id !== sectionId)
        : [...prev, sectionId]
    )
  }

  const selectAllSections = () => {
    setSelectedSections(reportSections.map((section) => section.id))
  }

  const clearAllSections = () => {
    setSelectedSections([])
  }

  const handleDownload = async (format, useSelected = false) => {
    if (useSelected && selectedSections.length === 0) {
      setDownloadErr('Select at least one section before downloading.')
      return
    }
    const loadingKey = useSelected ? `selected-${format}` : format
    setDownloading(loadingKey)
    setDownloadMsg('')
    setDownloadErr('')
    try {
      const selectedAgents = reportSections
        .filter((s) => s.isAgent && selectedSections.includes(s.id))
        .map((s) => s.id)
      const params = useSelected
        ? {
            format,
            selection: 'custom',
            sections: selectedSections.join(','),
            ...(selectedAgents.length > 0 ? { agents: selectedAgents.join(',') } : {}),
          }
        : { format, selection: 'full' }
      const response = await api.get(`/research/${taskId}/report/download`, {
        params,
        responseType: 'blob',
      })
      const blob = new Blob([response.data], {
        type: format === 'pdf' ? 'application/pdf' : 'text/markdown; charset=utf-8',
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      const tickerSlug = (report?.header?.ticker || 'stock').replace(/[^a-zA-Z0-9._-]/g, '_')
      a.href = url
      a.download = `research-${tickerSlug}-${taskId}${useSelected ? '-custom' : ''}.${format}`
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      setDownloadMsg(
        `${useSelected ? 'Selected ' : ''}${format.toUpperCase()} report downloaded successfully.`
      )
    } catch (err) {
      const status = err.response?.status
      if (status === 401) {
        setDownloadErr('Authentication required. Please log in again.')
      } else if (status === 403) {
        setDownloadErr('You are not authorized to download this report.')
      } else if (status === 404) {
        setDownloadErr('Research task not found.')
      } else if (status === 409) {
        setDownloadErr('Report is not available yet for export.')
      } else {
        setDownloadErr(err.response?.data?.detail || `Unable to download ${format.toUpperCase()} report.`)
      }
    } finally {
      setDownloading('')
    }
  }

  if (loading) {
    return (
      <main className="min-h-screen bg-slate-950 text-white p-6 md:p-10">
        <div className="max-w-7xl mx-auto">
          <p className="text-slate-400">Loading institutional research report…</p>
        </div>
      </main>
    )
  }

  if (error) {
    return (
      <main className="min-h-screen bg-slate-950 text-white p-6 md:p-10">
        <div className="max-w-5xl mx-auto space-y-4">
          <Link to="/dashboard" className="inline-flex items-center gap-2 text-sm text-cyan-400 hover:text-cyan-300">
            <ArrowLeft size={16} /> Back to Dashboard
          </Link>
          <div className="bg-red-950/30 border border-red-500/30 rounded-xl p-5 text-red-200">
            {error}
          </div>
        </div>
      </main>
    )
  }

  const hdr = report?.header || {}
  const ov = report?.company_overview || {}
  const ex = report?.executive_summary || {}
  const agents = report?.agents || {}
  const cc = report?.consolidated_conclusion || {}
  const dq = report?.data_quality || {}

  const fund = agents.fundamental || {}
  const fm = fund.metrics || {}
  const ml = agents.fundamental_ml || {}
  const tech = agents.technical || {}
  const ti = tech.indicators || {}
  const news = agents.news || {}
  const risk = agents.risk || {}
  const rm = risk.metrics || {}
  const rc = risk.classification || {}
  const har = agents.har_rv || {}
  const hf = har.features || {}

  const mlProbData = Object.entries(ml.probabilities || {}).map(([name, val]) => ({
    name,
    probability: Number(val),
  }))
  const techRows = (tech.historical_data || []).filter((r) => r && r.Close != null)
  const riskDrawdown = Array.isArray(risk.drawdown_history) ? risk.drawdown_history : []

  return (
    <main className="min-h-screen bg-slate-950 text-white p-6 md:p-10">
      <div className="max-w-7xl mx-auto space-y-8">
        {/* Top Navigation & Export Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <Link
            to="/dashboard"
            className="inline-flex items-center gap-2 text-sm text-cyan-400 hover:text-cyan-300 transition"
          >
            <ArrowLeft size={16} /> Back to Dashboard
          </Link>

          <div className="flex flex-wrap items-center gap-3">
            <ThemeSelector compact />
            <button
              type="button"
              onClick={() => handleDownload('md')}
              disabled={!!downloading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-700 bg-slate-900 text-slate-200 text-sm font-medium hover:bg-slate-800 disabled:opacity-50 transition"
            >
              {downloading === 'md' ? <RefreshCw size={15} className="animate-spin" /> : <FileText size={15} />}
              {downloading === 'md' ? 'Generating Markdown…' : 'Download Markdown'}
            </button>

            <button
              type="button"
              onClick={() => handleDownload('pdf')}
              disabled={!!downloading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 text-slate-950 text-sm font-semibold hover:bg-cyan-400 disabled:opacity-50 transition shadow-lg shadow-cyan-500/20"
            >
              {downloading === 'pdf' ? <RefreshCw size={15} className="animate-spin" /> : <Download size={15} />}
              {downloading === 'pdf' ? 'Generating PDF…' : 'Download PDF'}
            </button>
          </div>
        </div>

        {downloadMsg && (
          <div className="bg-emerald-950/40 border border-emerald-500/30 text-emerald-200 px-4 py-3 rounded-xl text-sm flex items-center gap-2">
            <CheckCircle2 size={16} /> {downloadMsg}
          </div>
        )}
        {downloadErr && (
          <div className="bg-red-950/40 border border-red-500/30 text-red-200 px-4 py-3 rounded-xl text-sm flex items-center gap-2">
            <AlertTriangle size={16} /> {downloadErr}
          </div>
        )}

        {/* A. REPORT COVER / HEADER */}
        <header className="bg-gradient-to-br from-slate-900 via-slate-900 to-slate-950 border border-slate-800 rounded-2xl p-6 md:p-8 shadow-xl">
          <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
            <div>
              <p className="text-xs uppercase tracking-widest text-cyan-400 font-semibold">
                Institutional Equity Research Report · Task #{hdr.task_id}
              </p>
              <h1 className="text-3xl md:text-4xl font-bold text-white mt-2">
                {hdr.company_name} ({hdr.ticker})
              </h1>
              <p className="text-sm text-slate-400 mt-2">
                Exchange: {fmtPlain(hdr.market)} · Horizon: {fmtPlain(hdr.requested_period)} · Generated: {fmtDate(hdr.generated_at)}
              </p>
            </div>
            <div className="flex items-center gap-3">
              <AgentStatusBadge status={hdr.status} />
            </div>
          </div>
        </header>

        {/* CUSTOMIZE YOUR RESEARCH REPORT */}
        <section
          aria-label="Customize Your Research Report"
          className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4"
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-4">
            <div>
              <h2 className="text-lg font-semibold text-white">
                Customize Your Research Report
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Select the analysis sections you want to include in your downloadable research report.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-cyan-300 bg-cyan-500/10 border border-cyan-500/20 px-3 py-1.5 rounded-lg">
                {selectedSections.length} of {reportSections.length} sections selected.
              </span>
              <button
                type="button"
                onClick={selectAllSections}
                className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-950/60 text-xs font-medium text-slate-200 hover:bg-slate-800 transition"
              >
                Select All
              </button>
              <button
                type="button"
                onClick={clearAllSections}
                className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-950/60 text-xs font-medium text-slate-200 hover:bg-slate-800 transition"
              >
                Clear All
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {reportSections.map((section) => {
              const checked = selectedSections.includes(section.id)
              return (
                <label
                  key={section.id}
                  className={`flex items-center gap-3 p-3 rounded-xl border cursor-pointer transition ${
                    checked
                      ? 'bg-cyan-500/10 border-cyan-500/40 text-white'
                      : 'bg-slate-950/50 border-slate-800 text-slate-400 hover:border-slate-700'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleSection(section.id)}
                    className="h-4 w-4 accent-cyan-400 rounded"
                  />
                  <span className="text-sm font-medium">{section.label}</span>
                </label>
              )
            })}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800">
            <p className="text-xs text-slate-400">
              {selectedSections.length === 0
                ? 'Select at least one section to enable custom report download.'
                : 'Only the checked sections above will be included in the downloaded file.'}
            </p>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => handleDownload('md', true)}
                disabled={!!downloading || selectedSections.length === 0}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-slate-700 bg-slate-950 text-slate-200 text-sm font-medium hover:bg-slate-800 disabled:opacity-40 disabled:cursor-not-allowed transition"
              >
                {downloading === 'selected-md' ? <RefreshCw size={15} className="animate-spin" /> : <FileText size={15} />}
                {downloading === 'selected-md' ? 'Generating Selected Markdown…' : 'Download Selected Markdown'}
              </button>

              <button
                type="button"
                onClick={() => handleDownload('pdf', true)}
                disabled={!!downloading || selectedSections.length === 0}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 text-slate-950 text-sm font-semibold hover:bg-cyan-400 disabled:opacity-40 disabled:cursor-not-allowed transition shadow-lg shadow-cyan-500/20"
              >
                {downloading === 'selected-pdf' ? <RefreshCw size={15} className="animate-spin" /> : <Download size={15} />}
                {downloading === 'selected-pdf' ? 'Generating Selected PDF…' : 'Download Selected PDF'}
              </button>
            </div>
          </div>
        </section>

        {/* FIVE-AGENT SPECIALIST CARDS */}
        <section aria-label="Specialist Research Agents" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              Five-Agent Research Architecture (4 Specialists + Supervisor · Click any card for dedicated analysis)
            </h2>
            <span className="text-xs text-slate-500">
              {ex.completed_specialist_count ?? Math.min(ex.completed_agent_count ?? 0, 4)} of {ex.total_specialist_count ?? 4} specialists completed
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {FIVE_AGENT_LIST.map((item) => {
              const ag = agents[item.key] || { status: 'Unavailable', interpretation: item.shortDesc }
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => navigate(`/research/${taskId}/agents/${item.routeSlug}`)}
                  className="text-left bg-slate-900 border border-slate-800 hover:border-cyan-500/50 rounded-xl p-5 transition group flex flex-col justify-between gap-3"
                >
                  <div className="flex items-start justify-between gap-2 w-full">
                    <h3 className="font-semibold text-white group-hover:text-cyan-300 transition text-sm">
                      {item.title}
                    </h3>
                    <AgentStatusBadge status={ag.status} />
                  </div>
                  <p className="text-xs text-slate-400 line-clamp-2">
                    {ag.interpretation || item.shortDesc}
                  </p>
                  <span className="inline-flex items-center gap-1 text-xs font-medium text-cyan-400">
                    Inspect {item.title} <ArrowUpRight size={13} />
                  </span>
                </button>
              )
            })}
          </div>
        </section>

        {/* B. EXECUTIVE SUMMARY */}
        <SectionShell id="executive-summary" title="Executive Summary">
          <p className="text-sm text-slate-200 leading-relaxed">{ex.overall_conclusion}</p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
            <StatBox label="Fundamental Outlook" value={fmtPlain(ex.fundamental_outlook)} />
            <StatBox label="Fundamental ML Prediction" value={fmtPlain(ex.fundamental_ml_prediction)} />
            <StatBox label="Technical Outlook" value={fmtPlain(ex.technical_outlook)} />
            <StatBox label="Sentiment Outlook" value={fmtPlain(ex.sentiment_outlook)} />
            <StatBox label="Risk Outlook" value={fmtPlain(ex.risk_outlook)} />
            <StatBox label="HAR-RV Volatility Outlook" value={fmtPlain(ex.har_rv_outlook)} />
          </div>
        </SectionShell>

        {/* C. COMPANY OVERVIEW */}
        <SectionShell id="company-overview" title="Company Overview">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <StatBox label="Company Name" value={fmtPlain(ov.company_name)} />
            <StatBox label="Sector" value={fmtPlain(ov.sector)} />
            <StatBox label="Industry" value={fmtPlain(ov.industry)} />
            <StatBox label="Market Cap" value={fmtNumber(ov.market_cap)} />
          </div>
          {ov.business_description && (
            <p className="text-sm text-slate-300 leading-relaxed pt-2">{ov.business_description}</p>
          )}
        </SectionShell>

        {/* D. FUNDAMENTAL ANALYSIS */}
        <SectionShell
          id="fundamental"
          title="Fundamental Analysis"
          status={fund.status}
          agentSlug="fundamental"
          taskId={taskId}
        >
          <p className="text-sm text-slate-300">{fund.interpretation}</p>
          {fund.status === 'Completed' && (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <StatBox label="Revenue" value={fmtNumber(fm.revenue)} />
              <StatBox label="Revenue Growth" value={fmtPercent(fm.revenue_growth_percent)} />
              <StatBox label="Net Profit" value={fmtNumber(fm.net_profit)} />
              <StatBox label="Profit Margin" value={fmtPercent(fm.profit_margin_percent)} />
              <StatBox label="P/E Ratio" value={fmtNumber(fm.pe_ratio)} />
              <StatBox label="P/B Ratio" value={fmtNumber(fm.pb_ratio)} />
              <StatBox label="ROE" value={fmtPercent(fm.roe_percent)} />
              <StatBox label="Debt-to-Equity" value={fmtNumber(fm.debt_to_equity)} />
            </div>
          )}
        </SectionShell>

        {/* E. FUNDAMENTAL ML ANALYSIS */}
        <SectionShell
          id="fundamental-ml"
          title="Fundamental ML Analysis"
          status={ml.status}
          agentSlug="fundamental-ml"
          taskId={taskId}
        >
          <p className="text-sm text-slate-300">{ml.interpretation}</p>
          {ml.status === 'Completed' && (
            <>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <StatBox label="Model" value={fmtPlain(ml.model_name)} />
                <StatBox label="Predicted Class" value={fmtPlain(ml.predicted_class)} />
                <StatBox label="Class Probability" value={fmtPercent(ml.confidence_score)} />
                <StatBox label="Reported Accuracy" value={fmtPercent(ml.metrics?.accuracy)} />
              </div>
              {mlProbData.length > 0 && (
                <div className="pt-2">
                  <ResponsiveContainer width="100%" height={200}>
                    <BarChart data={mlProbData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
                      <Bar dataKey="probability" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </>
          )}
        </SectionShell>

        {/* F. TECHNICAL ANALYSIS */}
        <SectionShell
          id="technical"
          title="Technical Analysis"
          status={tech.status}
          agentSlug="technical"
          taskId={taskId}
        >
          <p className="text-sm text-slate-300">{tech.interpretation}</p>
          {tech.status === 'Completed' && (
            <>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <StatBox label="Close Price" value={fmtNumber(ti.close)} />
                <StatBox label="Trend Direction" value={fmtPlain(tech.trend_direction)} />
                <StatBox label="Trading Signal" value={fmtPlain(tech.trading_signal)} />
                <StatBox label="RSI (14)" value={fmtNumber(ti.rsi14)} />
              </div>
              {techRows.length > 0 && (
                <ResponsiveContainer width="100%" height={240}>
                  <LineChart data={techRows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="Date" hide />
                    <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
                    <Line type="monotone" dataKey="Close" stroke="#38bdf8" dot={false} strokeWidth={2} />
                    {techRows.some((r) => r.SMA20 != null) && (
                      <Line type="monotone" dataKey="SMA20" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              )}
            </>
          )}
        </SectionShell>

        {/* G. NEWS & SENTIMENT */}
        <SectionShell
          id="news"
          title="News & Sentiment Analysis"
          status={news.status}
          agentSlug="news"
          taskId={taskId}
        >
          <p className="text-sm text-slate-300">{news.interpretation}</p>
          {Array.isArray(news.articles) && news.articles.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs uppercase text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2">Headline</th>
                    <th className="py-2">Source</th>
                    <th className="py-2">Published</th>
                    <th className="py-2">Sentiment</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {news.articles.slice(0, 6).map((a, i) => (
                    <tr key={i}>
                      <td className="py-2.5 pr-4 text-white">{a.title}</td>
                      <td className="py-2.5 pr-4 text-slate-400">{a.publisher || a.source || 'Unavailable'}</td>
                      <td className="py-2.5 pr-4 text-slate-400">{fmtDate(a.published_at)}</td>
                      <td className="py-2.5 capitalize text-cyan-300">{a.sentiment}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </SectionShell>

        {/* H. RISK ANALYSIS */}
        <SectionShell
          id="risk"
          title="Risk Analysis"
          status={risk.status}
          agentSlug="risk"
          taskId={taskId}
        >
          <p className="text-sm text-slate-300">{risk.interpretation}</p>
          {risk.status === 'Completed' && (
            <>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <StatBox label="Risk Category" value={fmtPlain(rc.level)} />
                <StatBox label="Annualized Volatility" value={fmtPercent(rm.annualized_volatility_percent)} />
                <StatBox label="Max Drawdown" value={fmtPercent(rm.maximum_drawdown_percent)} />
                <StatBox label="Daily VaR (95%)" value={fmtPercent(rm.daily_var_95_percent)} />
              </div>
              {riskDrawdown.length > 0 && (
                <ResponsiveContainer width="100%" height={200}>
                  <AreaChart data={riskDrawdown}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="date" hide />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }} />
                    <Area type="monotone" dataKey="drawdown_percent" stroke="#ef4444" fill="#ef4444" fillOpacity={0.2} />
                  </AreaChart>
                </ResponsiveContainer>
              )}
            </>
          )}
        </SectionShell>

        {/* I. HAR-RV VOLATILITY (Integrated inside Risk Analysis) */}
        <SectionShell
          id="har-rv"
          title="3B. HAR-RV Volatility Forecast (Integrated in Risk Analysis)"
          status={har.status}
          agentSlug="har-rv"
          taskId={taskId}
        >
          <p className="text-sm text-slate-300">{har.interpretation}</p>
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
            DISCLAIMER: Future stock prices and volatility forecasts displayed here are model-generated predictions, not actual market prices. These estimates are uncertain and are not guaranteed. Actual market prices may differ significantly.
          </div>
          {har.status === 'Completed' && (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <StatBox label="Annualized Forecast" value={fmtPercent(har.annualized_volatility_percent)} />
              <StatBox label="Daily RV" value={fmtNumber(hf.rv_daily, 6)} />
              <StatBox label="Weekly RV" value={fmtNumber(hf.rv_weekly, 6)} />
              <StatBox label="Monthly RV" value={fmtNumber(hf.rv_monthly, 6)} />
            </div>
          )}
        </SectionShell>

        {/* J. CONSOLIDATED CONCLUSION */}
        <SectionShell id="conclusion" title="Consolidated Research Conclusion">
          <p className="text-sm text-slate-200">{cc.overall_assessment}</p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-400 mb-2">
                Key Positive Factors
              </h3>
              {cc.positive_factors?.length ? (
                <ul className="text-xs text-slate-300 space-y-1.5 list-disc pl-4">
                  {cc.positive_factors.map((f, i) => <li key={i}>{f}</li>)}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">None identified from available metrics.</p>
              )}
            </div>

            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-red-400 mb-2">
                Key Negative Factors
              </h3>
              {cc.negative_factors?.length ? (
                <ul className="text-xs text-slate-300 space-y-1.5 list-disc pl-4">
                  {cc.negative_factors.map((f, i) => <li key={i}>{f}</li>)}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">None identified from available metrics.</p>
              )}
            </div>

            <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-400 mb-2">
                Important Risks
              </h3>
              {cc.key_risks?.length ? (
                <ul className="text-xs text-slate-300 space-y-1.5 list-disc pl-4">
                  {cc.key_risks.map((f, i) => <li key={i}>{f}</li>)}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">No quantitative risk metrics recorded.</p>
              )}
            </div>
          </div>
        </SectionShell>

        {/* K. DATA QUALITY & LIMITATIONS */}
        <SectionShell id="data-quality" title="Data Quality & Limitations">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs text-slate-300">
            <div>
              <p className="font-semibold text-slate-200 mb-1">Agent Availability</p>
              <p>Failed Agents: {dq.failed_agents?.length ? dq.failed_agents.join(', ') : 'None'}</p>
              <p className="mt-1">Unavailable Agents: {dq.unavailable_agents?.length ? dq.unavailable_agents.join(', ') : 'None'}</p>
              <p className="mt-1">Last Updated: {fmtDate(dq.last_updated)}</p>
            </div>
            <div>
              <p className="font-semibold text-slate-200 mb-1">Disclosures & Limitations</p>
              <ul className="space-y-1 list-disc pl-4 text-slate-400">
                {(dq.limitations || []).map((lim, i) => <li key={i}>{lim}</li>)}
              </ul>
            </div>
          </div>
        </SectionShell>
      </div>
    </main>
  )
}
