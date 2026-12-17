import type { ReactNode } from 'react'
import type { AnalysisResponse } from '../types'
import { formatMs, formatPercent } from '../format'
import { IconAlert, IconCheck, IconClock, IconDatabase, IconImage, IconMinus, IconScan, IconText, IconX } from './icons'


type State = 'idle' | 'running' | 'done' | 'warn' | 'skip' | 'error'

interface Step {
  label: string
  icon: ReactNode
  state: State
  detail: string
}

interface Props {
  file: File | null
  result: AnalysisResponse | null
  loading: boolean
  error: string | null
  selectedPlate: number
  ocrTag?: string
}

/** Mirrors the real state of the current analysis; nothing here is simulated. */
export function Pipeline({ file, result, loading, error, selectedPlate, ocrTag = 'YOLOv3' }: Props) {
  const TECH: Record<string, string> = { 'Détection': 'YOLOv3', 'Lecture OCR': ocrTag, 'Registre': 'SQLite' }
  const plate = result?.plates.find((p) => p.index === selectedPlate) ?? result?.plates[0]
  const running = (label: string, icon: ReactNode): Step => ({ label, icon, state: 'running', detail: 'En cours…' })
  const idle = (label: string, icon: ReactNode): Step => ({ label, icon, state: 'idle', detail: 'En attente' })

  const steps: Step[] = [
    {
      label: 'Image',
      icon: <IconImage />,
      state: file ? 'done' : 'idle',
      detail: file ? (result ? `${result.image.width} × ${result.image.height} px` : 'Chargée') : 'Aucune image',
    },
  ]

  if (loading) {
    steps.push(running('Détection', <IconScan />), running('Lecture OCR', <IconText />), running('Registre', <IconDatabase />))
  } else if (error && file) {
    steps.push(
      { label: 'Détection', icon: <IconScan />, state: 'error', detail: 'Échec de l’analyse' },
      idle('Lecture OCR', <IconText />),
      idle('Registre', <IconDatabase />),
    )
  } else if (!result) {
    steps.push(idle('Détection', <IconScan />), idle('Lecture OCR', <IconText />), idle('Registre', <IconDatabase />))
  } else if (!plate) {
    steps.push(
      { label: 'Détection', icon: <IconScan />, state: 'warn', detail: 'Aucune plaque' },
      { label: 'Lecture OCR', icon: <IconText />, state: 'skip', detail: 'Non effectuée' },
      { label: 'Registre', icon: <IconDatabase />, state: 'skip', detail: 'Non effectuée' },
    )
  } else {
    const n = result.plates.length
    steps.push(
      {
        label: 'Détection',
        icon: <IconScan />,
        state: 'done',
        detail: n > 1 ? `${n} plaques` : `1 plaque · ${formatPercent(plate.detection_confidence)}`,
      },
      {
        label: 'Lecture OCR',
        icon: <IconText />,
        state: plate.recognition.status === 'valid' ? 'done' : 'warn',
        detail: { valid: 'Format valide', invalid: 'Format invalide', empty: 'Aucun caractère' }[plate.recognition.status],
      },
      {
        label: 'Registre',
        icon: <IconDatabase />,
        state: { found: 'done', not_found: 'warn', not_performed: 'skip' }[plate.lookup.status] as State,
        detail: { found: 'Véhicule trouvé', not_found: 'Non trouvé', not_performed: 'Non effectuée' }[plate.lookup.status],
      },
    )
  }

  return (
    <nav className="pipeline" aria-label="Étapes de l’analyse">
      <ol>
        {steps.map((step, i) => (
          <li key={step.label} className={`step is-${step.state}`}>
            <span className="step-icon">
              {step.state === 'done' ? <IconCheck /> : step.state === 'warn' ? <IconAlert /> : step.state === 'error' ? <IconX /> : step.state === 'skip' ? <IconMinus /> : step.icon}
            </span>
            <span className="step-text">
              <span className="step-label">
                <span className="step-num">{i + 1}</span>
                {step.label}
                {TECH[step.label] && <span className="step-tech">{TECH[step.label]}</span>}
              </span>
              <span className="step-detail">{step.detail}</span>
            </span>
          </li>
        ))}
      </ol>
      {result && !loading && (
        <span className="pipeline-time" title="Temps de traitement serveur">
          <IconClock /> {formatMs(result.processing_ms)}
        </span>
      )}
    </nav>
  )
}
