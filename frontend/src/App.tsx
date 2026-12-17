import { useEffect, useRef, useState } from 'react'
import { analyzeImage, ApiError, fetchHealth, fetchSystem } from './api'
import { ImagePanel } from './components/ImagePanel'
import { Mark } from './components/icons'
import { Pipeline } from './components/Pipeline'
import { ResultsPanel } from './components/ResultsPanel'
import type { AnalysisResponse, SystemInfo } from './types'

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [result, setResult] = useState<AnalysisResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [selectedPlate, setSelectedPlate] = useState(1)
  const [highlightedChar, setHighlightedChar] = useState<number | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)
  const [system, setSystem] = useState<SystemInfo | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    let cancelled = false
    const check = () =>
      fetchHealth().then((ok) => {
        if (cancelled) return
        setOnline(ok)
        if (ok) fetchSystem().then((info) => !cancelled && info && setSystem((prev) => prev ?? info))
      })
    check()
    const timer = window.setInterval(check, 15000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [])

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  const reset = () => {
    abortRef.current?.abort()
    setResult(null)
    setError(null)
    setLoading(false)
    setSelectedPlate(1)
    setHighlightedChar(null)
    setUploadError(null)
  }

  const selectFile = (next: File) => {
    reset()
    setFile(next)
    setPreviewUrl(URL.createObjectURL(next))
  }

  const removeFile = () => {
    reset()
    setFile(null)
    setPreviewUrl(null)
  }

  const analyze = async () => {
    if (!file) return
    const controller = new AbortController()
    abortRef.current?.abort()
    abortRef.current = controller
    setLoading(true)
    setError(null)
    setUploadError(null)
    setResult(null)
    setSelectedPlate(1)
    setHighlightedChar(null)
    try {
      const response = await analyzeImage(file, controller.signal)
      setResult(response)
      setOnline(true)
    } catch (err) {
      if ((err as Error).name === 'AbortError') return
      setError(err instanceof ApiError ? err.message : 'Une erreur inattendue est survenue.')
    } finally {
      if (abortRef.current === controller) setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <Mark />
          <span className="brand-name">VisionGuard</span>
          <span className="brand-sep" aria-hidden="true" />
          <span className="brand-module">
            <span className="module-tag">ANPR</span>
            <span className="brand-module-text">Reconnaissance de plaques</span>
          </span>
        </div>
        {online !== null && (
          <span className={`status${online ? ' is-online' : ' is-offline'}`}>
            <span className="status-dot" aria-hidden="true" />
            {online ? 'Service disponible' : 'Service indisponible'}
          </span>
        )}
      </header>

      <main className="workspace">
        <Pipeline
          file={file}
          result={result}
          loading={loading}
          error={error}
          selectedPlate={selectedPlate}
          ocrTag={system?.recognition_model.architecture ?? 'OCR'}
        />
        <ImagePanel
          file={file}
          previewUrl={previewUrl}
          result={result}
          loading={loading}
          selectedPlate={selectedPlate}
          highlightedChar={highlightedChar}
          onSelectFile={selectFile}
          uploadError={uploadError}
          onRejectFile={setUploadError}
          onRemove={removeFile}
          onAnalyze={analyze}
          onSelectPlate={setSelectedPlate}
        />
        <ResultsPanel
          result={result}
          system={system}
          error={error}
          loading={loading}
          selectedPlate={selectedPlate}
          onSelectPlate={(index) => {
            setSelectedPlate(index)
            setHighlightedChar(null)
          }}
          onHighlightChar={setHighlightedChar}
        />
      </main>
    </div>
  )
}
