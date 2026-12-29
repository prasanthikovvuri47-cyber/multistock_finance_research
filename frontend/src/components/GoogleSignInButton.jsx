import { useEffect, useRef, useState } from 'react'

const GOOGLE_CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID

export default function GoogleSignInButton({ onSuccess, onError, label = 'continue_with' }) {
  const buttonRef = useRef(null)
  const [ready, setReady] = useState(false)
  const [configMissing] = useState(!GOOGLE_CLIENT_ID)

  useEffect(() => {
    if (!GOOGLE_CLIENT_ID) return

    const initGsi = () => {
      if (!window.google?.accounts?.id || !buttonRef.current) return
      window.google.accounts.id.initialize({
        client_id: GOOGLE_CLIENT_ID,
        callback: (response) => {
          if (response?.credential) {
            onSuccess?.(response.credential)
          } else {
            onError?.('Google authentication did not return a valid credential.')
          }
        },
      })
      buttonRef.current.innerHTML = ''
      window.google.accounts.id.renderButton(buttonRef.current, {
        theme: 'outline',
        size: 'large',
        width: buttonRef.current.offsetWidth || 320,
        text: label,
        shape: 'rectangular',
      })
      setReady(true)
    }

    if (window.google?.accounts?.id) {
      initGsi()
      return
    }

    const existing = document.getElementById('google-identity-script')
    if (existing) {
      existing.addEventListener('load', initGsi)
      return () => existing.removeEventListener('load', initGsi)
    }

    const script = document.createElement('script')
    script.id = 'google-identity-script'
    script.src = 'https://accounts.google.com/gsi/client'
    script.async = true
    script.defer = true
    script.onload = initGsi
    script.onerror = () => onError?.('Unable to load Google Sign-In script.')
    document.body.appendChild(script)

    return () => {
      script.onload = null
      script.onerror = null
    }
  }, [label, onError, onSuccess])

  if (configMissing) {
    return (
      <button
        type="button"
        onClick={() =>
          onError?.(
            'Google Sign-In is not configured yet. Set VITE_GOOGLE_CLIENT_ID in frontend/.env and GOOGLE_CLIENT_ID in backend/.env.'
          )
        }
        className="w-full flex items-center justify-center gap-2.5 border border-slate-700 bg-slate-950 hover:bg-slate-800 text-slate-200 font-medium py-2.5 rounded-lg text-sm transition"
      >
        <svg viewBox="0 0 24 24" className="w-4 h-4" aria-hidden="true">
          <path fill="#4285F4" d="M23.52 12.27c0-.85-.08-1.68-.22-2.48H12v4.69h6.46a5.52 5.52 0 0 1-2.4 3.62v3h3.88c2.27-2.09 3.58-5.17 3.58-8.83z" />
          <path fill="#34A853" d="M12 24c3.24 0 5.95-1.07 7.94-2.9l-3.88-3c-1.07.72-2.45 1.15-4.06 1.15-3.12 0-5.77-2.11-6.72-4.96H1.28v3.1A12 12 0 0 0 12 24z" />
          <path fill="#FBBC05" d="M5.28 14.29A7.2 7.2 0 0 1 4.9 12c0-.8.14-1.57.38-2.29v-3.1H1.28A12 12 0 0 0 0 12c0 1.94.46 3.77 1.28 5.39l4-3.1z" />
          <path fill="#EA4335" d="M12 4.75c1.76 0 3.34.61 4.58 1.8l3.44-3.44C17.95 1.19 15.24 0 12 0A12 12 0 0 0 1.28 6.61l4 3.1C6.23 6.86 8.88 4.75 12 4.75z" />
        </svg>
        Continue with Google
      </button>
    )
  }

  return (
    <div className="w-full flex flex-col items-center">
      <div ref={buttonRef} className="w-full flex justify-center min-h-[42px]" />
      {!ready && (
        <span className="text-xs text-slate-400 mt-1">Loading Google Sign-In...</span>
      )}
    </div>
  )
}
