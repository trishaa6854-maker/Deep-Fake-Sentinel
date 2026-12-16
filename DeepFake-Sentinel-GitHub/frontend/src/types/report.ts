export type Verdict = 'no_indicators' | 'suspicious' | 'inconclusive'

export interface DetectorResult {
  id: string
  name: string
  task: 'ai_generated' | 'face_manipulation'
  modelVersion: string
  score: number | null // raw model score, NOT a calibrated probability
  calibrated: boolean
  finding: Verdict
  note?: string
}

// Positions are fractions of the image (0 to 1), so they work at any display size
export interface FaceBox {
  id: string
  x: number
  y: number
  width: number
  height: number
}

export interface HeatRegion {
  x: number // centre
  y: number // centre
  radius: number
  intensity: number // 0 to 1
}

export interface Report {
  analysisId: string
  source: 'fixture' | 'backend'
  createdAt: string
  media: {
    fileName: string
    sizeBytes: number
    width: number
    height: number
    sha256: string
  }
  verdict: Verdict
  verdictSummary: string
  agreement: 'agree' | 'disagree'
    faces: FaceBox[]
  heatmapRegions: HeatRegion[]
  detectors: DetectorResult[]
  limitations: string[]
}