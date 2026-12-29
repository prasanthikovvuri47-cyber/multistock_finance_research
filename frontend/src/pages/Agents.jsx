import { useMemo, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import api from '../services/api'
import { Activity, BrainCircuit, Newspaper, ShieldAlert, Gauge, Play, ArrowLeft, RefreshCw } from 'lucide-react'
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts'
import './Agents.css'

const AGENTS = [
  { id: 'fundamental', title: 'Fundamental analysis', path: 'fundamental', icon: Activity, desc: 'Financial performance, profitability, leverage and valuation.' },
  { id: 'fundamental-ml', title: 'Fundamental ML', path: 'fundamental-ml', icon: BrainCircuit, desc: 'Model-based assessment using the trained fundamental model.' },
  { id: 'technical', title: 'Technical analysis', path: 'technical', icon: Gauge, desc: 'Price history, SMA, EMA, RSI, MACD and volatility.' },
  { id: 'news', title: 'News & sentiment', path: 'news', icon: Newspaper, desc: 'Retrieved news, publication dates and VADER sentiment.' },
  { id: 'risk', title: 'Risk analysis', path: 'risk', icon: ShieldAlert, desc: 'Drawdown, volatility, financial risks and uncertainty.' },
  { id: 'har-rv', title: 'HAR-RV volatility', path: 'har-rv', icon: Gauge, desc: 'Five-day realized-variance forecast, when a compatible model is available.' },
]
const pretty = (v) => typeof v === 'number' ? (Number.isFinite(v) ? v.toLocaleString(undefined, { maximumFractionDigits: 3 }) : '—') : v == null ? '—' : typeof v === 'object' ? JSON.stringify(v, null, 2) : String(v)
function statusOf(data) {
  if (!data) return 'Not run'
  if (data.status === 'unavailable') return 'Unavailable'
  if (data.status === 'error' || data.status === 'failed') return 'Failed'
  return 'Completed'
}
export default function Agents() {
  const { symbol = 'INFY.NS' } = useParams()
  const [ticker, setTicker] = useState(decodeURIComponent(symbol))
  const [period, setPeriod] = useState('1y')
  const [results, setResults] = useState({})
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [active, setActive] = useState('fundamental')
  const run = async (agent) => {
    setBusy(agent.id); setError('')
    try {
      const response = await api.get(`/agents/${encodeURIComponent(ticker.trim().toUpperCase())}/${agent.path}`, { params: { period, interval: '1d' } })
      setResults(old => ({ ...old, [agent.id]: response.data }))
      setActive(agent.id)
    } catch (e) {
      const message = e.response?.data?.detail || e.message || 'Request failed'
      setResults(old => ({ ...old, [agent.id]: { status: 'error', reason: message } }))
      setActive(agent.id); setError(`${agent.title}: ${message}`)
    } finally { setBusy('') }
  }
  const runAll = async () => {
    for (const agent of AGENTS) await run(agent)
  }
  const selected = AGENTS.find(a => a.id === active)
  const data = results[active]
  const priceRows = useMemo(() => (data?.historical_data || []).filter(x => x.Close != null).slice(-120), [data])
  const statusClass = (s) => s === 'Completed' ? 'ok' : s === 'Failed' ? 'bad' : s === 'Unavailable' ? 'warn' : 'muted'
  return <main className="agents-page">
    <header className="agents-header"><div><Link to="/dashboard" className="back-link"><ArrowLeft size={16}/> Dashboard</Link><h1>Research agents</h1><p>Run each specialist independently and inspect its source output.</p></div>
      <div className="agent-controls"><input value={ticker} onChange={e=>setTicker(e.target.value)} aria-label="Ticker symbol" placeholder="Ticker e.g. INFY.NS"/><select value={period} onChange={e=>setPeriod(e.target.value)}><option value="6mo">6 months</option><option value="1y">1 year</option><option value="2y">2 years</option><option value="5y">5 years</option></select><button className="run-all" disabled={!!busy || !ticker.trim()} onClick={runAll}><Play size={15}/> Run all agents</button></div>
    </header>
    {error && <div className="agent-error">{error}</div>}
    <section className="agent-grid">{AGENTS.map(a=>{const Icon=a.icon;const s=statusOf(results[a.id]);return <button key={a.id} className={`agent-card ${active===a.id?'selected':''}`} onClick={()=>setActive(a.id)}><div className="agent-card-top"><span className="agent-icon"><Icon size={19}/></span><span className={`agent-status ${statusClass(s)}`}>{busy===a.id?'Running…':s}</span></div><h3>{a.title}</h3><p>{a.desc}</p><span className="agent-open">Inspect result →</span><button className="agent-run" disabled={!!busy || !ticker.trim()} onClick={e=>{e.stopPropagation();run(a)}}>{busy===a.id?<RefreshCw className="spin" size={14}/>:<Play size={14}/>} Run</button></button>})}</section>
    <section className="agent-result"><div className="result-heading"><div><span className="eyebrow">AGENT OUTPUT</span><h2>{selected?.title}</h2></div><span className={`agent-status ${statusClass(statusOf(data))}`}>{busy===active?'Running…':statusOf(data)}</span></div>
      {!data ? <div className="empty-result">Select an agent and press <b>Run</b> to retrieve live analysis for {ticker || 'your selected ticker'}.</div> : <>
        {data.reason && <div className="agent-warning">{data.reason}</div>}
        {data.note && <p className="agent-note">{data.note}</p>}
        {priceRows.length>0 && <div className="agent-chart"><h3>Historical price and indicator data</h3><ResponsiveContainer width="100%" height={280}><LineChart data={priceRows}><CartesianGrid strokeDasharray="3 3" stroke="#263244"/><XAxis dataKey="Date" hide/><YAxis domain={['auto','auto']} tick={{fill:'#93a4ba',fontSize:11}}/><Tooltip contentStyle={{background:'#111b2a',border:'1px solid #334155',color:'#e8eef8'}}/><Line type="monotone" dataKey="Close" stroke="#65a9ff" dot={false} strokeWidth={2}/>{priceRows.some(x=>x.SMA20!=null)&&<Line type="monotone" dataKey="SMA20" stroke="#e6b85c" dot={false}/>}</LineChart></ResponsiveContainer></div>}
        {Array.isArray(data.news) && <div className="news-list">{data.news.map((n,i)=><article key={i}><div><b>{n.title}</b><small>{n.publisher || n.source || 'Source unavailable'} · {n.published_at || 'Publication date unavailable'}</small><p>{n.summary}</p></div><span className={`sentiment ${n.sentiment}`}>{n.sentiment}</span>{n.url&&<a href={n.url} target="_blank" rel="noreferrer">Source ↗</a>}</article>)}</div>}
        {data && (
          <div className="mt-4 grid grid-cols-2 md:grid-cols-4 gap-3">
            {Object.entries(data)
              .filter(([, v]) => v !== null && typeof v !== 'object')
              .slice(0, 12)
              .map(([k, v]) => (
                <div key={k} className="bg-slate-900/90 border border-slate-800 rounded-lg p-3">
                  <p className="text-xs uppercase text-slate-400">{k.replace(/_/g, ' ')}</p>
                  <p className="text-sm font-medium text-white mt-1">{pretty(v)}</p>
                </div>
              ))}
          </div>
        )}
      </>}
    </section>
  </main>
}
