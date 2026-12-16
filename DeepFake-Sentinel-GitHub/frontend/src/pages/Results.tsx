import { useEffect, useState } from 'react'
import HeatmapViewer from '../components/HeatmapViewer'
import { demoImageUrl } from '../fixtures/demoImage'
import { demoReport } from '../fixtures/demoReport'
import { getBackendReport, getUploadedFile } from '../lib/uploadStore'
import type { BackendReport } from '../lib/api'
import type { Report, Verdict } from '../types/report'

const verdictStyle: Record<Verdict, { label: string; box: string; spectrumPosition: string }> = {
  no_indicators: {
    label: 'No strong manipulation indicators detected',
    box: 'result-verdict-positive',
    spectrumPosition: 'low',
  },
  suspicious: {
    label: 'Suspicious manipulation indicators detected',
    box: 'result-verdict-warning',
    spectrumPosition: 'high',
  },
  inconclusive: {
    label: 'Inconclusive: insufficient or conflicting evidence',
    box: 'result-verdict-neutral',
    spectrumPosition: 'middle',
  },
}

async function sha256Hex(file: File): Promise<string> {
  const buffer = await file.arrayBuffer()
  const hash = await crypto.subtle.digest('SHA-256', buffer)
  return Array.from(new Uint8Array(hash))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
}

export default function Results() {
  const backend = getBackendReport() as BackendReport | null
  const report: Report = backend ? mapBackendReport(backend) : demoReport
  const [uploaded] = useState(() => getUploadedFile())
  const [uploadUrl, setUploadUrl] = useState<string | null>(null)
  const [hash, setHash] = useState<string | null>(null)

  useEffect(() => {
    if (!uploaded) return
    const url = URL.createObjectURL(uploaded)
    setUploadUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [uploaded])

  useEffect(() => {
    if (!uploaded) return
    sha256Hex(uploaded)
      .then(setHash)
      .catch(() => setHash('could not be computed'))
  }, [uploaded])

  const fileName = uploaded ? uploaded.name : report.media.fileName
  const sizeBytes = uploaded ? uploaded.size : report.media.sizeBytes
  const shownHash = uploaded ? (hash ?? 'computing...') : report.media.sha256

  return (
    <div className="result-page max-w-3xl">
      {report.source === 'fixture' && (
        <p className="result-note mb-4 rounded border p-3 text-sm">
          Demo data: the verdict, scores, heatmap and face boxes were not produced by a real model.
          {uploaded && ' Only the image, file name, size and SHA-256 below come from your upload.'}
        </p>
      )}

      <h2 className="text-2xl font-semibold">Analysis Results</h2>
      <p className="mt-1 font-mono text-sm text-slate-500">ID: {report.analysisId}</p>

      <div className={`mt-6 rounded-lg border p-5 ${verdictStyle[report.verdict].box}`}>
        <p className="text-lg font-semibold">{verdictStyle[report.verdict].label}</p>
        <p className="mt-1 text-sm opacity-90">{report.verdictSummary}</p>
        <div className="risk-spectrum-section">
          <p className="risk-spectrum-title">Assessment spectrum</p>
          <div
            className="risk-spectrum"
            role="img"
            aria-label={`Categorical assessment: ${verdictStyle[report.verdict].label}. This is not a probability.`}
          >
            <span className={`risk-spectrum-marker risk-spectrum-marker-${verdictStyle[report.verdict].spectrumPosition}`} />
          </div>
          <div className="risk-spectrum-labels" aria-hidden="true">
            <span>No strong indicators</span>
            <span>Elevated indicators</span>
          </div>
          <p className="risk-spectrum-note">Categorical assessment only; model scores are not calibrated probabilities.</p>
        </div>
      </div>

      <h3 className="mt-8 text-lg font-semibold">Visual evidence</h3>
      <div className="mt-3">
        <HeatmapViewer
          imageUrl={uploaded ? (uploadUrl ?? demoImageUrl) : demoImageUrl}
          heatmapImageUrl={backend?.heatmap_url ?? null}
          faces={report.faces}
          heatRegions={report.source === 'fixture' ? report.heatmapRegions : []}
          isDemo={report.source === 'fixture'}
        />
      </div>

      <h3 className="mt-8 text-lg font-semibold">Detectors</h3>
      {report.agreement === 'disagree' && (
        <p className="mt-1 text-sm result-disagreement">The detectors disagree with each other.</p>
      )}
      <div className="mt-3 grid gap-4 sm:grid-cols-2">
        {report.detectors.map((d) => (
          <div key={d.id} className="rounded-lg border border-slate-800 p-4">
            <p className="font-medium">{d.name}</p>
            <p className="text-xs text-slate-500">Model: {d.modelVersion}</p>
            <p className="mt-3 text-sm">
              Finding: <span className="font-medium">{verdictStyle[d.finding].label}</span>
            </p>
            {d.score !== null && (
              <p className="mt-1 text-sm text-slate-300">
                Model score: {d.score.toFixed(2)}{' '}
                <span className="text-slate-500">
                  ({d.calibrated ? 'calibrated' : 'uncalibrated, not a probability'})
                </span>
              </p>
            )}
            {d.note && <p className="mt-2 text-xs text-slate-500">{d.note}</p>}
          </div>
        ))}
      </div>

      <h3 className="mt-8 text-lg font-semibold">Media information</h3>
      <dl className="mt-3 grid grid-cols-[8rem_1fr] gap-y-1 text-sm">
        <dt className="text-slate-500">File name</dt>
        <dd>{fileName}</dd>
        <dt className="text-slate-500">Size</dt>
        <dd>{(sizeBytes / 1024).toFixed(0)} KB</dd>
        {!uploaded && (
          <>
            <dt className="text-slate-500">Dimensions</dt>
            <dd>{report.media.width} Ã— {report.media.height}</dd>
          </>
        )}
        <dt className="text-slate-500">SHA-256</dt>
        <dd className="break-all font-mono text-xs">{shownHash}</dd>
      </dl>

      <h3 className="mt-8 text-lg font-semibold">Limitations</h3>
      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-400">
        {report.limitations.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
    </div>
  )
}

function mapBackendReport(report: BackendReport): Report {
  const assessment = report.final_assessment
  const verdict: Verdict =
    assessment.includes('No strong') ? 'no_indicators'
      : assessment.includes('Suspicious') ? 'suspicious'
        : 'inconclusive'

  return {
    analysisId: report.analysis_id,
    source: 'backend',
    createdAt: report.created_at,
    media: {
      fileName: 'Uploaded media',
      sizeBytes: 0,
      width: typeof report.metadata.width === 'number' ? report.metadata.width : 0,
      height: typeof report.metadata.height === 'number' ? report.metadata.height : 0,
      sha256: report.sha256_hash,
    },
    verdict,
    verdictSummary: report.confidence_note,
    agreement: report.agreement_summary.toLowerCase().includes('disagree') ? 'disagree' : 'agree',
    faces: report.faces ?? [],
    heatmapRegions: [],
    detectors: report.detector_outputs.map((detector, index) => {
      const finding: Verdict =
        detector.raw_score >= 0.65 ? 'suspicious'
          : detector.raw_score >= 0.35 ? 'inconclusive'
            : 'no_indicators'
      return {
        id: `${detector.task}-${index}`,
        name: detector.model_name || (detector.task === 'ai_generation' ? 'Sentinel-Vision v2' : 'Sentinel-Face v2'),
        task: detector.task === 'ai_generation' ? 'ai_generated' : 'face_manipulation',
        modelVersion: detector.model_version,
        score: detector.raw_score,
        calibrated: false,
        finding,
      }
    }),
    limitations: report.limitations,
  }
}
