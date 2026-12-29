import { Palette } from 'lucide-react'
import { THEME_OPTIONS, useTheme } from '../context/ThemeContext'

export default function ThemeSelector({ compact = false }) {
  const { theme, setTheme, customBg, setCustomBg } = useTheme()

  return (
    <div className="flex flex-wrap items-center gap-2">
      <div className="inline-flex items-center gap-2 rounded-lg border border-slate-700/70 bg-slate-900/80 px-2.5 py-1.5 text-xs">
        <Palette size={14} className="text-cyan-400 shrink-0" />
        {!compact && <span className="text-slate-400 hidden sm:inline">Theme:</span>}
        <select
          aria-label="Select application theme"
          value={theme}
          onChange={(e) => setTheme(e.target.value)}
          className="bg-transparent text-slate-200 outline-none cursor-pointer"
        >
          {THEME_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id} className="bg-slate-900 text-white">
              {opt.label}
            </option>
          ))}
        </select>
      </div>

      {theme === 'custom' && (
        <label className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/70 bg-slate-900/80 px-2.5 py-1 text-xs text-slate-300 cursor-pointer">
          <span>BG</span>
          <input
            type="color"
            aria-label="Custom background colour"
            value={customBg}
            onChange={(e) => setCustomBg(e.target.value)}
            className="h-5 w-6 cursor-pointer rounded border-0 bg-transparent p-0"
          />
        </label>
      )}
    </div>
  )
}
