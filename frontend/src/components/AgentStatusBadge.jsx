export default function AgentStatusBadge({ status }) {
  const normalized = String(status || 'Unavailable').trim()
  const lower = normalized.toLowerCase()

  const styles =
    lower === 'completed'
      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
      : lower === 'running' || lower === 'processing'
        ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30'
        : lower === 'pending'
          ? 'bg-slate-500/15 text-slate-300 border-slate-500/30'
          : lower === 'failed'
            ? 'bg-red-500/15 text-red-300 border-red-500/30'
            : 'bg-amber-500/15 text-amber-300 border-amber-500/30'

  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${styles}`}
    >
      {normalized}
    </span>
  )
}
