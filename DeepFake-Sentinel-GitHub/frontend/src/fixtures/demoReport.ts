import type { Report } from '../types/report'

export const demoReport: Report = {
  analysisId: 'DEMO-0001',
  source: 'fixture',
  createdAt: '2026-12-14T10:00:00Z',
  media: {
    fileName: 'sample-image.jpg',
    sizeBytes: 482113,
    width: 1024,
    height: 1024,
    sha256: 'demo-value-not-a-real-hash',
  },
  verdict: 'inconclusive',
  verdictSummary:
    'The detectors gave conflicting results, so no reliable conclusion can be drawn.',
  agreement: 'disagree',
    faces: [{ id: 'face-1', x: 0.3625, y: 0.267, width: 0.275, height: 0.367 }],
  heatmapRegions: [
    { x: 0.5, y: 0.4, radius: 0.35, intensity: 0.8 },
    { x: 0.62, y: 0.55, radius: 0.2, intensity: 0.5 },
  ],
  detectors: [
    {
      id: 'ai-gen-1',
      name: 'AI-generated image detector',
      task: 'ai_generated',
      modelVersion: 'demo-v0',
      score: 0.81,
      calibrated: false,
      finding: 'suspicious',
      note: 'Demo value. No real model has been run.',
    },
    {
      id: 'face-1',
      name: 'Facial manipulation detector',
      task: 'face_manipulation',
      modelVersion: 'demo-v0',
      score: 0.22,
      calibrated: false,
      finding: 'no_indicators',
      note: 'Demo value. No real model has been run.',
    },
  ],
  limitations: [
    'Model scores are uncalibrated and are not probabilities.',
    'Heatmaps show model influence, not proven manipulated pixels.',
    'Detectors may perform poorly on generators or compression levels not seen in training.',
  ],
}