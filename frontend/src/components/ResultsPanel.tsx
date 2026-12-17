import { useState, type ReactNode } from 'react'
import type { AnalysisResponse, PlateResult, SystemInfo } from '../types'
import { formatPercent, LOW_CONFIDENCE } from '../format'
import { IconAlert, IconCar, IconCheck, IconMinus, IconScan, IconUser } from './icons'
import { TechPanel } from './TechPanel'

interface Props {
  result: AnalysisResponse | null
  system: SystemInfo | null
  error: string | null
  loading: boolean
  selectedPlate: number
  onSelectPlate: (index: number) => void
  onHighlightChar: (index: number | null) => void
}

export function ResultsPanel({ result, system, error, loading, selectedPlate, onSelectPlate, onHighlightChar }: Props) {
  const plate = result?.plates.find((p) => p.index === selectedPlate) ?? result?.plates[0]
  const [view, setView] = useState<'result' | 'tech'>('result')

  return (
    <section className="panel panel-results" aria-labelledby="results-title" aria-busy={loading}>
      <header className="panel-header">
        <h2 id="results-title"><IconScan className="panel-icon" />Résultat de la reconnaissance</h2>
        <div className="segmented" role="tablist" aria-label="Vue">
          <button type="button" role="tab" aria-selected={view === 'result'} className={view === 'result' ? 'is-active' : ''} onClick={() => setView('result')}>
            Résultat
          </button>
          <button type="button" role="tab" aria-selected={view === 'tech'} className={view === 'tech' ? 'is-active' : ''} onClick={() => setView('tech')}>
            Détails techniques
          </button>
        </div>
      </header>

      <div className="panel-scroll">
      {result && !loading && result.plates.length > 1 && (
        <div className="plate-tabs" role="tablist" aria-label="Plaques détectées">
          {result.plates.map((p) => (
            <button
              key={p.index}
              type="button"
              role="tab"
              aria-selected={p.index === plate?.index}
              className={p.index === plate?.index ? 'is-active' : ''}
              onClick={() => onSelectPlate(p.index)}
            >
              Plaque {p.index}
            </button>
          ))}
        </div>
      )}
      {error && (
        <div className="notice notice-danger" role="alert">
          <IconAlert />
          <span><strong>Analyse impossible.</strong> {error}</span>
        </div>
      )}

      {view === 'tech' ? (
        <TechPanel system={system} result={loading ? null : result} plate={loading ? undefined : plate} />
      ) : loading ? (
        <div className="empty">
          <span className="spinner spinner-lg" aria-hidden="true" />
          <p className="empty-title">Analyse en cours</p>
          <p className="muted">Détection de la plaque, lecture des caractères et recherche dans le registre.</p>
        </div>
      ) : !result ? (
        !error && (
          <div className="empty">
            <PlateIcon />
            <p className="empty-title">Aucune analyse</p>
            <p className="muted">Importez une image puis lancez l’analyse.</p>
          </div>
        )
      ) : result.status === 'no_plate' || !plate ? (
        <div className="empty">
          <PlateIcon />
          <p className="empty-title">Aucune plaque détectée</p>
          <p className="muted">Le modèle de détection n’a localisé aucune plaque dans cette image.</p>
        </div>
      ) : (
        <PlateDetails plate={plate} onHighlightChar={onHighlightChar} />
      )}
      </div>
    </section>
  )
}

function PlateDetails({ plate, onHighlightChar }: { plate: PlateResult; onHighlightChar: (i: number | null) => void }) {
  const { ocr, recognition, lookup } = plate
  const uncertain = ocr.characters.some((c) => c.confidence < LOW_CONFIDENCE)

  return (
    <div className="result-body">
      {/* ---- Reading ---- */}
      <div className="reading">
        <div className="reading-head">
          <span className="eyebrow">Immatriculation lue</span>
          <RecognitionBadge status={recognition.status} />
        </div>

        {recognition.segments ? (
          <div className="plate" dir="ltr" aria-label={`Immatriculation ${ocr.text}`}>
            <span className="plate-seg">{recognition.segments.serial}</span>
            <span className="plate-sep" />
            <span className="plate-seg plate-ar" lang="ar">{recognition.segments.letter}</span>
            <span className="plate-sep" />
            <span className="plate-seg">{recognition.segments.region}</span>
          </div>
        ) : (
          <div className="plate plate-raw" dir="ltr">
            <span className="plate-seg ltr-override">{ocr.text || '—'}</span>
          </div>
        )}

        <dl className="kv">
          <div>
            <dt>Lecture brute</dt>
            <dd className="mono ltr-override">{ocr.text || '—'}</dd>
          </div>
          <div>
            <dt>Forme normalisée</dt>
            <dd className="mono ltr-override">{recognition.normalized ?? '—'}</dd>
          </div>
        </dl>
      </div>

      <div className="meters">
        <Meter label="Confiance de détection" value={plate.detection_confidence} />
        <Meter label="Confiance min. caractère" value={ocr.min_confidence} />
        <Meter label="Confiance moy. caractères" value={ocr.mean_confidence} />
      </div>

      {ocr.characters.length > 0 && (
        <div>
          <span className="eyebrow">Caractères reconnus</span>
          <div className="chars" dir="ltr">
            {ocr.characters.map((c, i) => (
              <span
                key={i}
                className={`char${c.confidence < LOW_CONFIDENCE ? ' is-low' : ''}`}
                onMouseEnter={() => onHighlightChar(i)}
                onMouseLeave={() => onHighlightChar(null)}
                tabIndex={0}
                onFocus={() => onHighlightChar(i)}
                onBlur={() => onHighlightChar(null)}
                title={`Confiance : ${formatPercent(c.confidence)}`}
              >
                <span className={`char-glyph${c.is_arabic ? ' plate-ar' : ''}`} lang={c.is_arabic ? 'ar' : undefined}>{c.char}</span>
                <span className="char-score">{Math.round(c.confidence * 100)}</span>
                <span className="char-bar"><span style={{ width: `${c.confidence * 100}%` }} /></span>
              </span>
            ))}
          </div>
        </div>
      )}

      {recognition.status === 'invalid' && (
        <div className="notice notice-warning">
          <IconAlert />
          <span>
            La lecture ne respecte pas le format marocain (chiffres · lettre arabe · région) : elle est incomplète
            ou erronée et ne peut pas être utilisée pour la recherche.
          </span>
        </div>
      )}
      {recognition.status === 'empty' && (
        <div className="notice notice-warning">
          <IconAlert />
          <span>Aucun caractère n’a été reconnu sur la plaque détectée.</span>
        </div>
      )}
      {recognition.status === 'valid' && uncertain && (
        <div className="notice notice-warning">
          <IconAlert />
          <span>Certains caractères ont une confiance inférieure à {LOW_CONFIDENCE * 100} % ; la lecture peut être erronée.</span>
        </div>
      )}

      {/* ---- Registry ---- */}
      <div className="registry">
        <div className={`lookup is-${lookup.status}`}>
          <span className="lookup-icon">
            {lookup.status === 'found' ? <IconCheck /> : lookup.status === 'not_found' ? <IconAlert /> : <IconMinus />}
          </span>
          <div className="lookup-text">
            <strong>
              {lookup.status === 'found' ? 'Véhicule trouvé' : lookup.status === 'not_found' ? 'Véhicule non trouvé' : 'Recherche non effectuée'}
            </strong>
            <span>
              {lookup.status === 'found' && (
                <>Correspondance exacte pour <span className="mono ltr-override">{recognition.normalized}</span></>
              )}
              {lookup.status === 'not_found' && (
                <>Aucun enregistrement pour <span className="mono ltr-override">{recognition.normalized}</span></>
              )}
              {lookup.status === 'not_performed' && 'Immatriculation invalide ou incomplète'}
            </span>
          </div>
        </div>

        {lookup.status === 'found' && lookup.record && (
          <>
            <div className="record-grid">
              <RecordCard icon={<IconCar />} title="Véhicule">
                <Fact label="Immatriculation">
                  <span className="mono ltr-override">{lookup.record.vehicle.normalized_plate}</span>
                </Fact>
                <Fact label="Marque">{lookup.record.vehicle.brand}</Fact>
                <Fact label="Modèle">{lookup.record.vehicle.model}</Fact>
                <Fact label="Couleur">{lookup.record.vehicle.color}</Fact>
                <Fact label="Année">{lookup.record.vehicle.year}</Fact>
                <Fact label="Catégorie">{lookup.record.vehicle.category}</Fact>
                <Fact label="Énergie">{lookup.record.vehicle.fuel}</Fact>
              </RecordCard>
              <RecordCard icon={<IconUser />} title="Titulaire enregistré">
                <Fact label="Identifiant">
                  <span className="mono">{lookup.record.owner.owner_ref}</span>
                </Fact>
                <Fact label="Prénom">{lookup.record.owner.first_name}</Fact>
                <Fact label="Nom">{lookup.record.owner.last_name}</Fact>
                <Fact label="Ville">{lookup.record.owner.city}</Fact>
                <Fact label="Adresse">{lookup.record.owner.address}</Fact>
              </RecordCard>
            </div>
            <p className="footnote">
              Registre de démonstration : données fictives. Le titulaire enregistré n’est pas nécessairement le conducteur.
            </p>
          </>
        )}
      </div>
    </div>
  )
}

function Meter({ label, value }: { label: string; value: number | null }) {
  const level = value == null ? 'none' : value < LOW_CONFIDENCE ? 'low' : value < 0.8 ? 'mid' : 'high'
  return (
    <div className={`meter is-${level}`}>
      <div className="meter-head">
        <span>{label}</span>
        <strong>{formatPercent(value)}</strong>
      </div>
      <div className="meter-track"><span style={{ width: `${(value ?? 0) * 100}%` }} /></div>
    </div>
  )
}

function RecordCard({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <div className="record-card">
      <h4 className="record-title"><span className="record-icon">{icon}</span>{title}</h4>
      <dl className="facts">{children}</dl>
    </div>
  )
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="fact">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}

function RecognitionBadge({ status }: { status: PlateResult['recognition']['status'] }) {
  if (status === 'valid') return <span className="badge badge-neutral">Format valide</span>
  if (status === 'empty') return <span className="badge badge-warning">Aucun caractère</span>
  return <span className="badge badge-warning">Format invalide</span>
}

function PlateIcon() {
  return (
    <svg width="44" height="44" viewBox="0 0 40 40" fill="none" aria-hidden="true" className="empty-icon">
      <rect x="4" y="13" width="32" height="14" rx="2.5" stroke="currentColor" strokeWidth="1.5" />
      <path d="M17 13v14M24 13v14" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  )
}
