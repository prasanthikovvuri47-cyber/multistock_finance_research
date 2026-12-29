
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Circle,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Workflow,
  XCircle,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts'

import { useAuth } from '../../context/AuthContext'
import api from '../../services/api'

const pick = (...values) =>
  values.find((value) => value !== null && value !== undefined && value !== '')

const formatNumber = (value, suffix = '') => {
  if (value === null || value === undefined || value === '') {
    return 'Not available'
  }

  const parsed = Number(value)

  return Number.isFinite(parsed)
    ? `${parsed.toFixed(2)}${suffix}`
    : String(value)
}

function Metric({ label, value, hint }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
      <p className="text-xs text-slate-500">{label}</p>

      <p className="mt-2 text-xl font-semibold text-white">
        {value ?? 'Not available'}
      </p>

      {hint && (
        <p className="mt-1 text-xs text-slate-500">
          {hint}
        </p>
      )}
    </div>
  )
}

function StatusIcon({ status }) {
  const value = String(status || '').toLowerCase()

  if (['completed', 'success', 'available', 'passed'].includes(value)) {
    return <CheckCircle2 size={17} className="text-emerald-400" />
  }

  if (['failed', 'error', 'invalid'].includes(value)) {
    return <XCircle size={17} className="text-red-400" />
  }

  if (['running', 'processing', 'in_progress'].includes(value)) {
    return (
      <RefreshCw
        size={17}
        className="animate-spin text-cyan-400"
      />
    )
  }

  return <Circle size={17} className="text-slate-500" />
}

function RiskSupervisorPanel({ symbol, period = '1y' }) {
  const { token } = useAuth()

  const [risk, setRisk] = useState(null)
  const [riskLoading, setRiskLoading] = useState(false)
  const [riskError, setRiskError] = useState('')

  const [task, setTask] = useState(null)
  const [supervisorLoading, setSupervisorLoading] = useState(false)
  const [supervisorError, setSupervisorError] = useState('')

  const headers = useMemo(
    () => ({
      Authorization: `Bearer ${token}`,
    }),
    [token]
  )

  // =========================================
  // RISK ANALYSIS API
  // =========================================

  const fetchRisk = useCallback(async () => {
    if (!symbol || !token) return

    try {
      setRiskLoading(true)
      setRiskError('')

      const response = await api.get(
        `/stocks/${encodeURIComponent(symbol)}/risk-analysis`,
        {
          params: {
            period,
            interval: '1d',
          },
          headers,
        }
      )

      setRisk(response.data)
    } catch (error) {
      setRiskError(
        error.response?.data?.detail ||
        'Unable to load risk analysis.'
      )
    } finally {
      setRiskLoading(false)
    }
  }, [symbol, period, token, headers])

  useEffect(() => {
    fetchRisk()
  }, [fetchRisk])

  // =========================================
  // FETCH SUPERVISOR REPORT
  // =========================================

  const fetchTask = useCallback(
    async (taskId) => {
      const response = await api.get(
        `/research/${taskId}`,
        { headers }
      )

      setTask(response.data)

      return response.data
    },
    [headers]
  )

  // =========================================
  // RUN SUPERVISOR AGENT
  // =========================================

  const runSupervisor = async () => {
    if (!symbol || !token) return

    try {
      setSupervisorLoading(true)
      setSupervisorError('')
      setTask(null)

      const market = symbol.endsWith('.NS')
        ? 'NSE'
        : symbol.endsWith('.BO')
          ? 'BSE'
          : 'US'

      const created = await api.post(
        '/research/',
        {
          ticker: symbol,
          market,
          requested_period: period,
        },
        { headers }
      )

      const taskId = created.data?.task_id

      if (!taskId) {
        throw new Error('Research task ID was not returned.')
      }

      await api.post(
        `/research/${taskId}/execute`,
        {},
        { headers }
      )

      await fetchTask(taskId)

    } catch (error) {
      setSupervisorError(
        error.response?.data?.detail ||
        error.message ||
        'Supervisor research failed.'
      )
    } finally {
      setSupervisorLoading(false)
    }
  }

  // =========================================
  // REPORT DATA
  // =========================================

  const report = useMemo(() => {
    let value = task?.report || task?.result || {}

    if (typeof value === 'string') {
      try {
        value = JSON.parse(value)
      } catch {
        value = {}
      }
    }

    if (value?.report && typeof value.report === 'object') {
      value = value.report
    }

    return value || {}
  }, [task])

  const riskData =
    risk ||
    report.risk_analysis ||
    report.risk_result ||
    {}

  const metrics =
    riskData.risk_metrics ||
    riskData.metrics ||
    {}

  const composite =
    riskData.composite_risk ||
    riskData.composite_risk_score ||
    {}

  const score = pick(
    composite.score,
    composite.risk_score,
    riskData.risk_score,
    riskData.overall_risk_score
  )

  const classification = pick(
    composite.classification,
    riskData.risk_classification,
    riskData.risk_level
  )

  const components =
    composite.components ||
    riskData.risk_components ||
    {}

  const componentRows = Object.entries(components)
    .map(([name, value]) => ({
      name: name.replaceAll('_', ' '),
      score:
        typeof value === 'object'
          ? pick(value?.score, value?.value)
          : value,
    }))
    .filter((item) => Number.isFinite(Number(item.score)))

  const ledger = report.progress_ledger || report.agent_ledger || {}

  const ledgerRows = Array.isArray(ledger)
    ? ledger
    : Object.entries(ledger).map(([name, value]) => ({
        agent: name,
        ...(value || {}),
      }))

  const conflicts =
    report.conflicting_findings ||
    report.conflicts ||
    []

  const validation = report.validation || {}
  const errors = report.agent_errors || report.errors || {}

  const limitations =
    report.uncertainty_and_limitations ||
    report.limitations ||
    []

  const observationsRaw =
    riskData.risk_summary ||
    riskData.risk_observations ||
    riskData.financial_risks ||
    []

  const observations = Array.isArray(observationsRaw)
    ? observationsRaw
    : [observationsRaw]

  // =========================================
  // UI
  // =========================================

  return (
    <div className="mt-8 space-y-8">

      {/* =====================================
          RISK ANALYSIS
      ====================================== */}

      <section className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5 md:p-6">

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">

          <div>
            <div className="flex items-center gap-2">
              <ShieldAlert className="text-cyan-400" size={22} />

              <h2 className="text-xl font-bold text-white">
                Risk Analysis
              </h2>
            </div>

            <p className="mt-1 text-sm text-slate-400">
              Historical market risk, financial risk and data limitations for {symbol}.
            </p>
          </div>

          <button
            onClick={fetchRisk}
            disabled={riskLoading}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700 px-4 py-2 text-sm text-white hover:border-cyan-500 disabled:opacity-50"
          >
            <RefreshCw
              size={15}
              className={riskLoading ? 'animate-spin' : ''}
            />

            Refresh Risk
          </button>

        </div>

        {riskError && (
          <p className="mt-4 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-300">
            {riskError}
          </p>
        )}

        {riskLoading && !risk && (
          <p className="mt-5 text-sm text-slate-400">
            Calculating risk metrics...
          </p>
        )}

        {risk && (
          <>
            <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">

              <Metric
                label="Composite Risk Score"
                value={
                  score === undefined
                    ? 'Not available'
                    : `${formatNumber(score)}/100`
                }
                hint={classification || 'Classification unavailable'}
              />

              <Metric
                label="Annualized Volatility"
                value={formatNumber(
                  pick(
                    metrics.annualized_volatility_percent,
                    riskData.annualized_volatility_percent
                  ),
                  '%'
                )}
              />

              <Metric
                label="Maximum Drawdown"
                value={formatNumber(
                  pick(
                    metrics.maximum_drawdown_percent,
                    riskData.maximum_drawdown_percent
                  ),
                  '%'
                )}
              />

              <Metric
                label="Current Drawdown"
                value={formatNumber(
                  pick(
                    metrics.current_drawdown_percent,
                    riskData.current_drawdown_percent
                  ),
                  '%'
                )}
              />

              <Metric
                label="Daily VaR (95%)"
                value={formatNumber(
                  pick(
                    metrics.daily_var_95_percent,
                    riskData.daily_var_95_percent
                  ),
                  '%'
                )}
              />

              <Metric
                label="Beta"
                value={formatNumber(
                  pick(metrics.beta, riskData.beta)
                )}
              />

              <Metric
                label="Risk Classification"
                value={classification || 'Not available'}
              />

              <Metric
                label="Reliability Score"
                value={formatNumber(
                  pick(
                    composite.reliability_score,
                    riskData.reliability_score
                  ),
                  '/100'
                )}
                hint="Only shown when supplied by backend"
              />

            </div>

            {/* RISK COMPONENT CHART */}

            {componentRows.length > 0 && (
              <div className="mt-6">

                <h3 className="mb-3 font-semibold text-white">
                  Risk Component Breakdown
                </h3>

                <div className="h-64 rounded-xl border border-slate-800 bg-slate-950/60 p-3">

                  <ResponsiveContainer width="100%" height="100%">

                    <BarChart
                      data={componentRows}
                      layout="vertical"
                      margin={{
                        left: 15,
                        right: 20,
                      }}
                    >

                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke="#263244"
                      />

                      <XAxis
                        type="number"
                        domain={[0, 100]}
                        stroke="#94a3b8"
                      />

                      <YAxis
                        type="category"
                        dataKey="name"
                        width={145}
                        stroke="#94a3b8"
                        tick={{ fontSize: 11 }}
                      />

                      <Tooltip
                        contentStyle={{
                          background: '#0f172a',
                          border: '1px solid #334155',
                          color: '#fff',
                        }}
                      />

                      <Bar
                        dataKey="score"
                        fill="#22d3ee"
                        radius={[0, 5, 5, 0]}
                      />

                    </BarChart>

                  </ResponsiveContainer>

                </div>
              </div>
            )}

            {/* OBSERVATIONS AND SCENARIOS */}

            <div className="mt-6 grid gap-4 lg:grid-cols-2">

              <div className="rounded-xl border border-slate-800 p-4">

                <h3 className="font-semibold text-white">
                  Risk Observations
                </h3>

                <ul className="mt-3 space-y-2 text-sm text-slate-300">

                  {observations.filter(Boolean).length ? (
                    observations.filter(Boolean).map((item, index) => (
                      <li
                        key={index}
                        className="flex gap-2"
                      >
                        <AlertTriangle
                          size={15}
                          className="mt-0.5 shrink-0 text-amber-400"
                        />

                        {typeof item === 'string'
                          ? item
                          : item.description ||
                            item.message ||
                            JSON.stringify(item)}
                      </li>
                    ))
                  ) : (
                    <li className="text-slate-500">
                      No risk observations were returned.
                    </li>
                  )}

                </ul>
              </div>

              <div className="rounded-xl border border-slate-800 p-4">

                <h3 className="font-semibold text-white">
                  Alternative Scenarios
                </h3>

                <div className="mt-3 space-y-3 text-sm text-slate-300">

                  {Object.entries(
                    riskData.alternative_scenarios || {}
                  ).length ? (
                    Object.entries(
                      riskData.alternative_scenarios
                    ).map(([key, value]) => (
                      <div
                        key={key}
                        className="rounded-lg bg-slate-950 p-3"
                      >
                        <p className="font-medium capitalize text-cyan-300">
                          {key.replaceAll('_', ' ')}
                        </p>

                        <p className="mt-1 whitespace-pre-wrap text-slate-400">
                          {typeof value === 'string'
                            ? value
                            : JSON.stringify(value, null, 2)}
                        </p>
                      </div>
                    ))
                  ) : (
                    <p className="text-slate-500">
                      Scenario data is not available from the risk service.
                    </p>
                  )}

                </div>
              </div>

            </div>

            {/* RISK LIMITATIONS */}

            {(riskData.limitations || []).length > 0 && (
              <div className="mt-4 rounded-xl border border-amber-500/20 bg-amber-500/5 p-4">

                <h3 className="font-semibold text-amber-300">
                  Risk Limitations
                </h3>

                <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-300">
                  {riskData.limitations.map((item, index) => (
                    <li key={index}>{item}</li>
                  ))}
                </ul>

              </div>
            )}

          </>
        )}

      </section>

      {/* =====================================
          SUPERVISOR AGENT
      ====================================== */}

      <section className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5 md:p-6">

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">

          <div>
            <div className="flex items-center gap-2">

              <Workflow
                className="text-cyan-400"
                size={22}
              />

              <h2 className="text-xl font-bold text-white">
                Supervisor Agent
              </h2>

            </div>

            <p className="mt-1 text-sm text-slate-400">
              Run the LangGraph workflow and review agent execution, validation and conflicts.
            </p>
          </div>

          <button
            onClick={runSupervisor}
            disabled={supervisorLoading}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-400 px-4 py-2 font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-50"
          >

            {supervisorLoading ? (
              <RefreshCw
                size={16}
                className="animate-spin"
              />
            ) : (
              <Play size={16} />
            )}

            {supervisorLoading
              ? 'Running Agents...'
              : 'Run Supervisor Research'}

          </button>

        </div>

        {supervisorError && (
          <p className="mt-4 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-300">
            {supervisorError}
          </p>
        )}

        {task && (
          <>

            {/* TASK SUMMARY */}

            <div className="mt-5 grid gap-3 sm:grid-cols-3">

              <Metric
                label="Task ID"
                value={task.task_id ?? 'Not available'}
              />

              <Metric
                label="Workflow Status"
                value={task.status || report.status || 'Unknown'}
              />

              <Metric
                label="Execution Ledger Entries"
                value={ledgerRows.length}
              />

            </div>

            {/* AGENT LEDGER */}

            <div className="mt-6">

              <h3 className="mb-3 font-semibold text-white">
                Agent Execution Ledger
              </h3>

              <div className="overflow-x-auto rounded-xl border border-slate-800">

                <table className="w-full min-w-[600px] text-left text-sm">

                  <thead className="bg-slate-950 text-xs uppercase text-slate-500">

                    <tr>
                      <th className="p-3">Agent</th>
                      <th className="p-3">Status</th>
                      <th className="p-3">Attempts</th>
                      <th className="p-3">Duration</th>
                      <th className="p-3">Details</th>
                    </tr>

                  </thead>

                  <tbody>

                    {ledgerRows.length ? (
                      ledgerRows.map((item, index) => (
                        <tr
                          key={index}
                          className="border-t border-slate-800 text-slate-300"
                        >

                          <td className="p-3 font-medium capitalize">
                            {item.agent ||
                              item.agent_name ||
                              item.name ||
                              `Agent ${index + 1}`}
                          </td>

                          <td className="p-3">

                            <span className="inline-flex items-center gap-2">
                              <StatusIcon status={item.status} />
                              {item.status || 'Unknown'}
                            </span>

                          </td>

                          <td className="p-3">
                            {pick(
                              item.attempts,
                              item.retry_count,
                              item.retries,
                              '—'
                            )}
                          </td>

                          <td className="p-3">
                            {pick(
                              item.duration_seconds,
                              item.duration,
                              '—'
                            )}
                          </td>

                          <td className="p-3 text-xs text-slate-400">
                            {item.error ||
                              item.message ||
                              item.validation_note ||
                              '—'}
                          </td>

                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td
                          colSpan="5"
                          className="p-4 text-center text-slate-500"
                        >
                          Execution ledger is not available in this report.
                        </td>
                      </tr>
                    )}

                  </tbody>

                </table>

              </div>

            </div>

            {/* VALIDATION AND CONFLICTS */}

            <div className="mt-6 grid gap-4 lg:grid-cols-2">

              <div className="rounded-xl border border-slate-800 p-4">

                <h3 className="flex items-center gap-2 font-semibold text-white">

                  <ShieldCheck
                    size={17}
                    className="text-emerald-400"
                  />

                  Validation Results

                </h3>

                <pre className="mt-3 max-h-64 overflow-auto whitespace-pre-wrap break-words text-xs text-slate-300">
                  {JSON.stringify(validation, null, 2)}
                </pre>

              </div>

              <div className="rounded-xl border border-slate-800 p-4">

                <h3 className="flex items-center gap-2 font-semibold text-white">

                  <AlertTriangle
                    size={17}
                    className="text-amber-400"
                  />

                  Cross-Agent Conflicts

                </h3>

                {Array.isArray(conflicts) && conflicts.length > 0 ? (
                  <ul className="mt-3 space-y-2 text-sm text-slate-300">

                    {conflicts.map((item, index) => (
                      <li
                        key={index}
                        className="rounded-lg bg-slate-950 p-3"
                      >
                        {typeof item === 'string'
                          ? item
                          : item.description ||
                            item.finding ||
                            JSON.stringify(item)}
                      </li>
                    ))}

                  </ul>
                ) : (
                  <p className="mt-3 text-sm text-slate-500">
                    No conflicts were reported, or conflict details are unavailable.
                  </p>
                )}

              </div>

            </div>

            {/* AGENT ERRORS */}

            {Object.keys(errors || {}).length > 0 && (
              <div className="mt-4 rounded-xl border border-red-500/20 bg-red-500/5 p-4">

                <h3 className="font-semibold text-red-300">
                  Agent Errors
                </h3>

                <pre className="mt-2 whitespace-pre-wrap break-words text-xs text-slate-300">
                  {JSON.stringify(errors, null, 2)}
                </pre>

              </div>
            )}

            {/* LIMITATIONS */}

            {Array.isArray(limitations) && limitations.length > 0 && (
              <div className="mt-4 rounded-xl border border-slate-800 p-4">

                <h3 className="flex items-center gap-2 font-semibold text-white">

                  <Activity size={16} />

                  Uncertainty & Limitations

                </h3>

                <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-400">

                  {limitations.map((item, index) => (
                    <li key={index}>
                      {typeof item === 'string'
                        ? item
                        : JSON.stringify(item)}
                    </li>
                  ))}

                </ul>

              </div>
            )}

          </>
        )}

        {!task && !supervisorLoading && !supervisorError && (
          <div className="mt-5 rounded-xl border border-dashed border-slate-700 p-6 text-center">

            <Activity
              className="mx-auto text-slate-500"
              size={25}
            />

            <p className="mt-2 text-sm text-slate-400">
              Select Run Supervisor Research to start the multi-agent workflow.
            </p>

          </div>
        )}

      </section>

    </div>
  )
}

export default RiskSupervisorPanel
