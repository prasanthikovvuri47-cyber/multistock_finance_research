import { createContext, useContext, useEffect, useState } from 'react'

const ThemeContext = createContext(null)

const THEME_STORAGE_KEY = 'masr_theme'
const CUSTOM_BG_STORAGE_KEY = 'masr_custom_bg'

export const THEME_OPTIONS = [
  { id: 'dark', label: 'Professional Dark' },
  { id: 'light', label: 'Professional Light' },
  { id: 'blue', label: 'Professional Blue' },
  { id: 'custom', label: 'Custom Background' },
]

function hexToRgb(hex) {
  const clean = (hex || '#0b1120').replace('#', '')
  const full = clean.length === 3
    ? clean.split('').map((c) => c + c).join('')
    : clean.padEnd(6, '0').slice(0, 6)
  const num = parseInt(full, 16)
  return {
    r: (num >> 16) & 255,
    g: (num >> 8) & 255,
    b: num & 255,
  }
}

function mixColor(hex, targetRgb, amount) {
  const { r, g, b } = hexToRgb(hex)
  const nr = Math.round(r + (targetRgb.r - r) * amount)
  const ng = Math.round(g + (targetRgb.g - g) * amount)
  const nb = Math.round(b + (targetRgb.b - b) * amount)
  return `rgb(${nr}, ${ng}, ${nb})`
}

function getRelativeLuminance(hex) {
  const { r, g, b } = hexToRgb(hex)
  const toLinear = (c) => {
    const s = c / 255
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * toLinear(r) + 0.7152 * toLinear(g) + 0.0722 * toLinear(b)
}

function applyThemeTokens(theme, customBg) {
  const root = document.documentElement
  root.setAttribute('data-theme', theme)

  if (theme === 'light') {
    root.style.colorScheme = 'light'
    root.style.setProperty('--bg-app', '#f3f6fb')
    root.style.setProperty('--bg-card', '#ffffff')
    root.style.setProperty('--bg-card-subtle', '#f8fafc')
    root.style.setProperty('--bg-input', '#ffffff')
    root.style.setProperty('--bg-hover', '#eef2f7')
    root.style.setProperty('--border-color', '#d5dee9')
    root.style.setProperty('--border-subtle', '#e2e8f0')
    root.style.setProperty('--text-primary', '#0f172a')
    root.style.setProperty('--text-secondary', '#334155')
    root.style.setProperty('--text-muted', '#64748b')
    root.style.setProperty('--accent-primary', '#0284c7')
    root.style.setProperty('--chart-grid', '#e2e8f0')
    root.style.setProperty('--chart-text', '#475569')
    root.style.setProperty('--tooltip-bg', '#ffffff')
    root.style.setProperty('--tooltip-border', '#cbd5e1')
    root.style.setProperty('--tooltip-text', '#0f172a')
  } else if (theme === 'blue') {
    root.style.colorScheme = 'dark'
    root.style.setProperty('--bg-app', '#07142b')
    root.style.setProperty('--bg-card', '#0d2142')
    root.style.setProperty('--bg-card-subtle', '#0a1933')
    root.style.setProperty('--bg-input', '#08152b')
    root.style.setProperty('--bg-hover', '#132d57')
    root.style.setProperty('--border-color', '#1e3a6d')
    root.style.setProperty('--border-subtle', '#172e57')
    root.style.setProperty('--text-primary', '#f0f6ff')
    root.style.setProperty('--text-secondary', '#cbdcf7')
    root.style.setProperty('--text-muted', '#8aa9d6')
    root.style.setProperty('--accent-primary', '#38bdf8')
    root.style.setProperty('--chart-grid', '#1b3563')
    root.style.setProperty('--chart-text', '#9dbce8')
    root.style.setProperty('--tooltip-bg', '#0b1c38')
    root.style.setProperty('--tooltip-border', '#254a87')
    root.style.setProperty('--tooltip-text', '#f0f6ff')
  } else if (theme === 'custom') {
    const lum = getRelativeLuminance(customBg)
    const isLight = lum > 0.42
    root.style.colorScheme = isLight ? 'light' : 'dark'
    root.style.setProperty('--bg-app', customBg)
    if (isLight) {
      root.style.setProperty('--bg-card', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.65))
      root.style.setProperty('--bg-card-subtle', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.35))
      root.style.setProperty('--bg-input', '#ffffff')
      root.style.setProperty('--bg-hover', mixColor(customBg, { r: 15, g: 23, b: 42 }, 0.08))
      root.style.setProperty('--border-color', mixColor(customBg, { r: 15, g: 23, b: 42 }, 0.22))
      root.style.setProperty('--border-subtle', mixColor(customBg, { r: 15, g: 23, b: 42 }, 0.14))
      root.style.setProperty('--text-primary', '#0f172a')
      root.style.setProperty('--text-secondary', '#334155')
      root.style.setProperty('--text-muted', '#475569')
      root.style.setProperty('--accent-primary', '#0284c7')
      root.style.setProperty('--chart-grid', mixColor(customBg, { r: 15, g: 23, b: 42 }, 0.15))
      root.style.setProperty('--chart-text', '#334155')
      root.style.setProperty('--tooltip-bg', '#ffffff')
      root.style.setProperty('--tooltip-border', '#cbd5e1')
      root.style.setProperty('--tooltip-text', '#0f172a')
    } else {
      root.style.setProperty('--bg-card', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.07))
      root.style.setProperty('--bg-card-subtle', mixColor(customBg, { r: 0, g: 0, b: 0 }, 0.22))
      root.style.setProperty('--bg-input', mixColor(customBg, { r: 0, g: 0, b: 0 }, 0.28))
      root.style.setProperty('--bg-hover', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.12))
      root.style.setProperty('--border-color', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.18))
      root.style.setProperty('--border-subtle', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.12))
      root.style.setProperty('--text-primary', '#f8fafc')
      root.style.setProperty('--text-secondary', '#cbd5e1')
      root.style.setProperty('--text-muted', '#94a3b8')
      root.style.setProperty('--accent-primary', '#22d3ee')
      root.style.setProperty('--chart-grid', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.12))
      root.style.setProperty('--chart-text', '#cbd5e1')
      root.style.setProperty('--tooltip-bg', mixColor(customBg, { r: 15, g: 23, b: 42 }, 0.5))
      root.style.setProperty('--tooltip-border', mixColor(customBg, { r: 255, g: 255, b: 255 }, 0.22))
      root.style.setProperty('--tooltip-text', '#f8fafc')
    }
  } else {
    // Professional Dark (default)
    root.style.colorScheme = 'dark'
    root.style.setProperty('--bg-app', '#080f1d')
    root.style.setProperty('--bg-card', '#0f172a')
    root.style.setProperty('--bg-card-subtle', '#0b1220')
    root.style.setProperty('--bg-input', '#020617')
    root.style.setProperty('--bg-hover', '#1e293b')
    root.style.setProperty('--border-color', '#1e293b')
    root.style.setProperty('--border-subtle', '#1e293b')
    root.style.setProperty('--text-primary', '#f8fafc')
    root.style.setProperty('--text-secondary', '#cbd5e1')
    root.style.setProperty('--text-muted', '#94a3b8')
    root.style.setProperty('--accent-primary', '#22d3ee')
    root.style.setProperty('--chart-grid', '#1e293b')
    root.style.setProperty('--chart-text', '#94a3b8')
    root.style.setProperty('--tooltip-bg', '#0f172a')
    root.style.setProperty('--tooltip-border', '#334155')
    root.style.setProperty('--tooltip-text', '#f8fafc')
  }
}

export function ThemeProvider({ children }) {
  const [theme, setTheme] = useState(() => localStorage.getItem(THEME_STORAGE_KEY) || 'dark')
  const [customBg, setCustomBg] = useState(() => localStorage.getItem(CUSTOM_BG_STORAGE_KEY) || '#111827')

  useEffect(() => {
    localStorage.setItem(THEME_STORAGE_KEY, theme)
    localStorage.setItem(CUSTOM_BG_STORAGE_KEY, customBg)
    applyThemeTokens(theme, customBg)
  }, [theme, customBg])

  return (
    <ThemeContext.Provider value={{ theme, setTheme, customBg, setCustomBg }}>
      {children}
    </ThemeContext.Provider>
  )
}

export function useTheme() {
  const ctx = useContext(ThemeContext)
  if (!ctx) {
    return {
      theme: 'dark',
      setTheme: () => {},
      customBg: '#111827',
      setCustomBg: () => {},
    }
  }
  return ctx
}
