import { useEffect, useRef, useState, type DragEvent } from 'react'
import type { AnalysisResponse } from '../types'
import { formatBytes, formatPercent } from '../format'
import { IconImage, IconUpload } from './icons'

const ACCEPTED_TYPES = ['image/jpeg', 'image/png']
const ACCEPTED_EXT = /\.(jpe?g|png)$/i
const MAX_BYTES = 15 * 1024 * 1024

function validateFile(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type) && !ACCEPTED_EXT.test(file.name)) {
    return 'Format non pris en charge. Formats acceptés : JPG, JPEG, PNG.'
  }
  if (file.size === 0) return 'Le fichier est vide.'
  if (file.size > MAX_BYTES) return 'Fichier trop volumineux (maximum 15 Mo).'
  return null
}

interface Props {
  file: File | null
  previewUrl: string | null
  result: AnalysisResponse | null
  loading: boolean
  selectedPlate: number
  highlightedChar: number | null
  uploadError: string | null
  onSelectFile: (file: File) => void
  onRejectFile: (message: string) => void
  onRemove: () => void
  onAnalyze: () => void
  onSelectPlate: (index: number) => void
}

export function ImagePanel(props: Props) {
  const { file, previewUrl, result, loading } = props
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const stageRef = useRef<HTMLDivElement>(null)
  const [stage, setStage] = useState({ w: 0, h: 0 })
  const [natural, setNatural] = useState<{ url: string; w: number; h: number } | null>(null)

  // Fit the image (and its detection overlay) exactly inside the available stage.
  useEffect(() => {
    const el = stageRef.current
    if (!el) return
    const observer = new ResizeObserver(([entry]) =>
      setStage({ w: entry.contentRect.width, h: entry.contentRect.height }),
    )
    observer.observe(el)
    return () => observer.disconnect()
  }, [previewUrl])

  const dims = natural && natural.url === previewUrl ? natural : null
  const scale = dims && stage.w > 0 && stage.h > 0 ? Math.min(stage.w / dims.w, stage.h / dims.h) : 0
  const frameStyle = dims && scale
    ? { width: Math.floor(dims.w * scale), height: Math.floor(dims.h * scale) }
    : { visibility: 'hidden' as const }

  const pick = (files: FileList | null) => {
    const next = files?.[0]
    if (!next) return
    const problem = validateFile(next)
    if (problem) props.onRejectFile(problem)
    else props.onSelectFile(next)
  }

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    if (!loading) pick(event.dataTransfer.files)
  }

  const dragHandlers = {
    onDragOver: (event: DragEvent) => {
      event.preventDefault()
      if (!loading) setDragging(true)
    },
    onDragLeave: () => setDragging(false),
    onDrop,
  }

  const input = (
    <input
      ref={inputRef}
      type="file"
      accept=".jpg,.jpeg,.png,image/jpeg,image/png"
      hidden
      onChange={(event) => {
        pick(event.target.files)
        event.target.value = ''
      }}
    />
  )

  return (
    <section className="panel panel-image" aria-labelledby="image-title">
      <header className="panel-header">
        <h2 id="image-title"><IconImage className="panel-icon" />Image du véhicule</h2>
        {file && (
          <div className="panel-actions">
            <button type="button" className="btn btn-ghost" disabled={loading} onClick={() => inputRef.current?.click()}>
              Remplacer
            </button>
            <button type="button" className="btn btn-ghost" disabled={loading} onClick={props.onRemove}>
              Retirer
            </button>
          </div>
        )}
      </header>
      {input}

      {!file || !previewUrl ? (
        <button
          type="button"
          className={`dropzone${dragging ? ' is-dragging' : ''}`}
          onClick={() => inputRef.current?.click()}
          {...dragHandlers}
        >
          <span className="dropzone-icon"><IconUpload width={22} height={22} /></span>
          <span className="dropzone-title">Déposez une image du véhicule</span>
          <span className="dropzone-hint">ou</span>
          <span className="btn btn-secondary">Parcourir les fichiers</span>
          <span className="dropzone-hint">JPG, JPEG ou PNG · 15 Mo maximum</span>
        </button>
      ) : (
        <div ref={stageRef} className={`preview${dragging ? ' is-dragging' : ''}`} {...dragHandlers}>
          <div className="preview-frame" style={frameStyle}>
            <img
              src={previewUrl}
              alt="Image importée"
              onLoad={(event) => {
                const img = event.currentTarget
                setNatural({ url: previewUrl, w: img.naturalWidth, h: img.naturalHeight })
              }}
              onError={() => props.onRejectFile('Aperçu impossible : le fichier semble corrompu.')}
            />
            {result?.plates.map((plate) => (
              <button
                type="button"
                key={plate.index}
                className={`det-box${plate.index === props.selectedPlate ? ' is-selected' : ''}`}
                style={{
                  left: `${(plate.box.x / result.image.width) * 100}%`,
                  top: `${(plate.box.y / result.image.height) * 100}%`,
                  width: `${(plate.box.width / result.image.width) * 100}%`,
                  height: `${(plate.box.height / result.image.height) * 100}%`,
                }}
                onClick={() => props.onSelectPlate(plate.index)}
                aria-label={`Plaque ${plate.index}`}
              >
                <span className="det-corners" aria-hidden="true" />
                <span className="det-label">
                  {result.plates.length > 1 && `${plate.index} · `}
                  {formatPercent(plate.detection_confidence)}
                </span>
              </button>
            ))}
            {loading && (
              <div className="preview-busy" aria-hidden="true">
                <span className="scanline" />
              </div>
            )}
          </div>
        </div>
      )}

      {props.uploadError && (
        <div className="notice notice-danger upload-error" role="alert">{props.uploadError}</div>
      )}

      {file && (
        <div className="file-bar">
          <span className="file-icon"><IconImage /></span>
          <div className="file-meta">
            <span className="file-name" title={file.name}>{file.name}</span>
            <span className="muted">
              {formatBytes(file.size)}
              {result && ` · ${result.image.width} × ${result.image.height} px`}
            </span>
          </div>
          <button type="button" className="btn btn-primary" onClick={props.onAnalyze} disabled={loading}>
            {loading && <span className="spinner" aria-hidden="true" />}
            {loading ? 'Analyse en cours…' : result ? 'Relancer l’analyse' : 'Analyser'}
          </button>
        </div>
      )}

      {result && result.plates.length > 0 && (
        <div className="crops">
          <h3 className="section-title">
            {result.plates.length > 1 ? 'Plaques extraites' : 'Plaque extraite'}
          </h3>
          <div className="crop-list">
            {result.plates.map((plate) => (
              <button
                type="button"
                key={plate.index}
                className={`crop${plate.index === props.selectedPlate ? ' is-selected' : ''}`}
                onClick={() => props.onSelectPlate(plate.index)}
                aria-pressed={plate.index === props.selectedPlate}
              >
                {result.plates.length > 1 && <span className="crop-index">Plaque {plate.index}</span>}
                <span className="crop-frame">
                  <span className="crop-inner">
                  <img src={plate.crop} alt={`Plaque extraite ${plate.index}`} />
                  {plate.index === props.selectedPlate && props.highlightedChar != null && (() => {
                    const c = plate.ocr.characters[props.highlightedChar]
                    if (!c) return null
                    return (
                      <span
                        className="char-box"
                        style={{
                          left: `${(c.box.x / plate.crop_size.width) * 100}%`,
                          top: `${(c.box.y / plate.crop_size.height) * 100}%`,
                          width: `${(c.box.width / plate.crop_size.width) * 100}%`,
                          height: `${(c.box.height / plate.crop_size.height) * 100}%`,
                        }}
                      />
                    )
                  })()}
                  </span>
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}
