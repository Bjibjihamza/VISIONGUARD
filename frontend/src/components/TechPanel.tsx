import type { ReactNode } from 'react'
import type { AnalysisResponse, NetworkInfo, PlateResult, SystemInfo } from '../types'
import { formatPercent } from '../format'

const num = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 2 })
const ms = (v: number) => `${num.format(Math.round(v))} ms`

interface Props {
  system: SystemInfo | null
  result: AnalysisResponse | null
  plate: PlateResult | undefined
}

/** Technical view of the AI pipeline: real model metadata and measured values only. */
export function TechPanel({ system, result, plate }: Props) {
  return (
    <div className="tech">
      {result && (
        <section className="tech-section">
          <h3 className="eyebrow">Dernière analyse</h3>
          <Timeline result={result} ocrLabel={system?.recognition_model.architecture ?? 'OCR'} />

          <div className="tech-stats">
            <Stat label="Candidats plaque (avant NMS)" value={result.detection.candidates} />
            <Stat label="Plaques retenues (après NMS)" value={result.detection.kept} />
            {plate && plate.ocr.candidates != null && <Stat label="Candidats caractères (avant NMS)" value={plate.ocr.candidates} />}
            {plate && <Stat label="Caractères retenus" value={plate.ocr.characters.length} />}
          </div>

          {plate && (
            <>
              <Rows>
                <Row label="Boîte plaque (x, y, l, h)">
                  <span className="mono">
                    {plate.box.x}, {plate.box.y}, {plate.box.width}, {plate.box.height} px
                  </span>
                </Row>
                <Row label="Score de détection">{formatPercent(plate.detection_confidence)}</Row>
                <Row label="Recadrage envoyé à l’OCR">
                  <span className="mono">{plate.crop_size.width}×{plate.crop_size.height} px</span>
                </Row>
              </Rows>

              {plate.ocr.characters.length > 0 && (
                <div className="tech-table-wrap">
                  <table className="tech-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Classe</th>
                        <th>Car.</th>
                        <th className="num">Score</th>
                        <th className="num">Boîte (x, y, l, h)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {plate.ocr.characters.map((c, i) => (
                        <tr key={i}>
                          <td className="muted">{i + 1}</td>
                          <td className="mono">{c.token}</td>
                          <td className={c.is_arabic ? 'plate-ar' : ''} lang={c.is_arabic ? 'ar' : undefined}>{c.char}</td>
                          <td className="num">{formatPercent(c.confidence)}</td>
                          <td className="num mono">{c.box.x}, {c.box.y}, {c.box.width}, {c.box.height}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </section>
      )}

      {system ? (
        <>
          <section className="tech-section">
            <h3 className="eyebrow">Modèles</h3>
            <div className="model-grid">
              <ModelCard step="1" title="Détection de plaque" info={system.detection_model}>
                <Row label="Classes">{system.detection_model.classes.length} · <span className="mono">{system.detection_model.classes.join(', ')}</span></Row>
                {system.detection_model.crop_size && (
                  <Row label="Recadrage de sortie"><span className="mono">{system.detection_model.crop_size}</span></Row>
                )}
              </ModelCard>
              <ModelCard step="2" title="Reconnaissance des caractères" info={system.recognition_model}>
                {system.recognition_model.classes.length > 0 && (
                  <Row label="Classes">{system.recognition_model.classes.length} · chiffres 0–9 et lettres arabes</Row>
                )}
                {system.recognition_model.arabic_tokens && (
                  <Row label="Jetons arabes">
                    <span className="tokens">
                      {Object.entries(system.recognition_model.arabic_tokens).map(([token, ch]) => (
                        <span key={token} className="token">
                          <span className="mono">{token}</span>
                          <span className="plate-ar" lang="ar">{ch}</span>
                        </span>
                      ))}
                    </span>
                  </Row>
                )}
              </ModelCard>
            </div>
          </section>

          <section className="tech-section">
            <h3 className="eyebrow">Exécution et post-traitement</h3>
            <Rows>
              <Row label="Moteur de lecture">
                {system.recognition_model.architecture} · {system.runtime.ocr_engine}
                {system.runtime.ocr_fallback && <span className="muted"> · {system.runtime.ocr_fallback}</span>}
              </Row>
              <Row label="Moteur d’inférence">{system.runtime.engine} · {system.runtime.device}</Row>
              <Row label="Chargement des modèles">{ms(system.runtime.models_load_ms)} (une fois, au démarrage)</Row>
              <Row label="Ordre des caractères">{system.postprocessing.character_order}</Row>
              <Row label="Format de plaque">
                <span className="mono ltr-override">{system.postprocessing.plate_format}</span>
              </Row>
              <Row label="Registre">
                {system.registry.engine} · {system.registry.matching} · {system.registry.records} enregistrements
              </Row>
            </Rows>
          </section>
        </>
      ) : (
        <p className="muted">Informations sur les modèles indisponibles (service injoignable).</p>
      )}
    </div>
  )
}

function Timeline({ result, ocrLabel }: { result: AnalysisResponse; ocrLabel: string }) {
  const { detection, recognition, lookup } = result.timings_ms
  const parts = [
    { key: 'det', label: 'Détection YOLOv3', value: detection },
    { key: 'ocr', label: `Caractères ${ocrLabel}`, value: recognition },
    { key: 'db', label: 'Registre', value: lookup },
  ]
  const total = Math.max(1, detection + recognition + lookup)
  return (
    <div className="timeline">
      <div className="timeline-bar" aria-hidden="true">
        {parts.map((p) => (
          <span key={p.key} className={`seg seg-${p.key}`} style={{ flexGrow: Math.max(p.value / total, 0.015) }} />
        ))}
      </div>
      <div className="timeline-legend">
        {parts.map((p) => (
          <span key={p.key}>
            <i className={`dot seg-${p.key}`} />
            {p.label} <strong>{ms(p.value)}</strong>
          </span>
        ))}
        <span className="timeline-total">Total serveur <strong>{ms(result.processing_ms)}</strong></span>
      </div>
    </div>
  )
}

function ModelCard({ step, title, info, children }: { step: string; title: string; info: NetworkInfo; children: ReactNode }) {
  return (
    <div className="model-card">
      <div className="model-head">
        <span className="model-step">{step}</span>
        <div>
          <strong>{title}</strong>
          <span className="muted">{info.task}</span>
        </div>
        <span className="model-tag">{info.architecture}</span>
      </div>
      <Rows>
        <Row label="Moteur">{info.framework}</Row>
        {info.convolutional_layers != null && (
          <Row label="Structure">
            {info.convolutional_layers} couches conv. · {info.residual_blocks} blocs résiduels · {info.detection_scales} échelles
          </Row>
        )}
        {info.output_layers && <Row label="Sorties"><span className="mono">{info.output_layers.join(', ')}</span></Row>}
        <Row label="Entrée">
          <span className="mono">{info.inference_input}</span>
          {info.trained_input && <span className="muted"> (entraînement {info.trained_input})</span>}
        </Row>
        {info.dictionary_size != null && <Row label="Dictionnaire">{info.dictionary_size} caractères</Row>}
        {info.score_threshold != null && (
          <Row label="Seuil de confiance"><span className="mono">{num.format(info.score_threshold)}</span></Row>
        )}
        {info.nms_score_threshold != null && info.nms_iou_threshold != null && (
          <Row label="NMS (score / IoU)">
            <span className="mono">{num.format(info.nms_score_threshold)} / {num.format(info.nms_iou_threshold)}</span>
          </Row>
        )}
        <Row label="Poids">
          <span className="mono">{info.weights_file}</span> <span className="muted">· {num.format(info.weights_mb)} Mo</span>
        </Row>
        {children}
      </Rows>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: number }) {
  return (
    <div className="tech-stat">
      <strong>{value}</strong>
      <span>{label}</span>
    </div>
  )
}

function Rows({ children }: { children: ReactNode }) {
  return <dl className="facts tech-rows">{children}</dl>
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="fact">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}
