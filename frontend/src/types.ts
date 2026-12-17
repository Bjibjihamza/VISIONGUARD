export interface Box {
  x: number
  y: number
  width: number
  height: number
}

export interface OcrCharacter {
  char: string
  token: string
  is_arabic: boolean
  confidence: number
  box: Box
}

export interface VehicleRecord {
  vehicle: {
    normalized_plate: string
    brand: string
    model: string
    color: string
    year: number
    category: string
    fuel: string
  }
  owner: {
    owner_ref: string
    first_name: string
    last_name: string
    city: string
    address: string
  }
  synthetic: boolean
}

export interface PlateResult {
  index: number
  box: Box
  detection_confidence: number
  crop: string
  crop_size: { width: number; height: number }
  ocr: {
    text: string
    characters: OcrCharacter[]
    min_confidence: number | null
    mean_confidence: number | null
    candidates: number | null
    inference_ms: number
    engine?: string
  }
  recognition: {
    status: 'valid' | 'invalid' | 'empty'
    normalized: string | null
    segments: { serial: string; letter: string; region: string } | null
  }
  lookup: {
    status: 'found' | 'not_found' | 'not_performed'
    record: VehicleRecord | null
  }
}

export interface AnalysisResponse {
  status: 'plates_detected' | 'no_plate'
  processing_ms: number
  timings_ms: { detection: number; recognition: number; lookup: number }
  detection: { candidates: number; kept: number }
  image: { width: number; height: number }
  plates: PlateResult[]
}

export interface NetworkInfo {
  architecture: string
  framework: string
  task: string
  weights_file: string
  weights_mb: number
  layers?: number
  convolutional_layers?: number
  residual_blocks?: number
  detection_scales?: number
  output_layers?: string[]
  trained_input?: string
  inference_input: string
  classes: string[]
  dictionary_size?: number
  score_threshold?: number
  nms_score_threshold?: number
  nms_iou_threshold?: number
  crop_size?: string
  arabic_tokens?: Record<string, string>
}

export interface SystemInfo {
  runtime: {
    ocr_engine: string
    ocr_fallback: string | null
    engine: string
    device: string
    python: string
    models_load_ms: number
  }
  detection_model: NetworkInfo
  recognition_model: NetworkInfo
  postprocessing: { character_order: string; plate_format: string }
  registry: { engine: string; matching: string; records: number }
}
