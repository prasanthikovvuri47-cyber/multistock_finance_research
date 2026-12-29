export function fmtNumber(value, decimals = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return 'Data unavailable'
  }
  const num = Number(value)
  if (!Number.isFinite(num)) return 'Data unavailable'
  if (Math.abs(num) >= 1_000_000_000) {
    return `${(num / 1_000_000_000).toLocaleString(undefined, { maximumFractionDigits: decimals })}B`
  }
  if (Math.abs(num) >= 1_000_000) {
    return `${(num / 1_000_000).toLocaleString(undefined, { maximumFractionDigits: decimals })}M`
  }
  return num.toLocaleString(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: decimals,
  })
}

export function fmtPercent(value, decimals = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return 'Data unavailable'
  }
  const num = Number(value)
  if (!Number.isFinite(num)) return 'Data unavailable'
  return `${num.toFixed(decimals)}%`
}

export function fmtDate(value) {
  if (!value) return 'Data unavailable'
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return String(value)
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function fmtPlain(value) {
  if (value === null || value === undefined || value === '') {
    return 'Data unavailable'
  }
  return String(value)
}

export const AGENT_LIST = [
  {
    key: 'fundamental',
    routeSlug: 'fundamental',
    title: 'Fundamental Analysis',
    shortDesc: 'Revenue, profitability, balance sheet, cash flow, and valuation ratios.',
  },
  {
    key: 'fundamental_ml',
    routeSlug: 'fundamental-ml',
    title: 'Fundamental ML Analysis',
    shortDesc: 'Trained ML fundamental classification, probabilities, and model metrics.',
  },
  {
    key: 'technical',
    routeSlug: 'technical',
    title: 'Technical Analysis',
    shortDesc: 'Price action, moving averages, RSI, MACD, trend, and trading signals.',
  },
  {
    key: 'news',
    routeSlug: 'news',
    title: 'News & Sentiment Analysis',
    shortDesc: 'Latest market headlines, source attribution, and VADER sentiment scores.',
  },
  {
    key: 'risk',
    routeSlug: 'risk',
    title: 'Risk Analysis',
    shortDesc: 'Annualized volatility, beta, maximum drawdown, VaR, and risk classification.',
  },
  {
    key: 'har_rv',
    routeSlug: 'har-rv',
    title: 'HAR-RV Volatility Analysis',
    shortDesc: 'Realized variance components (daily, weekly, monthly) and 5-day forecast.',
  },
]

export const FIVE_AGENT_LIST = [
  {
    key: 'fundamental',
    routeSlug: 'fundamental',
    title: 'Fundamental Analysis',
    shortDesc: 'Financials, ML strength prediction, ML price forecast, and peer comparison.',
  },
  {
    key: 'technical',
    routeSlug: 'technical',
    title: 'Technical Analysis',
    shortDesc: 'Price action, moving averages, RSI, MACD, volume, and trading signals.',
  },
  {
    key: 'risk',
    routeSlug: 'risk',
    title: 'Risk Analysis',
    shortDesc: 'Volatility, drawdown, VaR/CVaR, beta, and integrated HAR-RV forecasts.',
  },
  {
    key: 'news',
    routeSlug: 'news',
    title: 'News & Sentiment',
    shortDesc: 'Latest market headlines, source attribution, and VADER sentiment scores.',
  },
]
