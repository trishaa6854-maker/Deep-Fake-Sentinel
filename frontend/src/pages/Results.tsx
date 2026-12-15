import { useEffect, useState } from 'react'
import HeatmapViewer from '../components/HeatmapViewer'
import { demoImageUrl } from '../fixtures/demoImage'
import { demoReport } from '../fixtures/demoReport'
import { getUploadedFile } from '../lib/uploadStore'
import type { Verdict } from '../types/report'
import type { Report } from '../types/report'
import type { BackendReport } from '../lib/api'
import { getBackendReport } from '../lib/uploadStore'
import { explainReport } from '../lib/api'

const verdictStyle: Record<Verdict, { label: string; box: string }> = {
  no_indicators: {
    label: 'No strong manipulation indicators detected',
    box: 'border-sky-800 bg-sky-950 text-sky-200',
  },
  suspicious: {
    label: 'Suspicious manipulation indicators detected',
    box: 'border-amber-800 bg-amber-950 text-amber-200',
  },
  inconclusive: {
    label: 'Inconclusive: insufficient or conflicting evidence',
    box: 'border-violet-800 bg-violet-950 text-violet-200',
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
  const [explanation, setExplanation] = useState<string | null>(null)
  const [explanationError, setExplanationError] = useState<string | null>(null)
  const [explaining, setExplaining] = useState(false)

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
    <div className="max-w-3xl">
      {report.source === 'fixture' && (
        <p className="mb-4 rounded border border-amber-900 bg-amber-950 p-3 text-sm text-amber-300">
          Demo data: the verdict, scores, heatmap and face boxes were not produced by a real model.
          {uploaded && ' Only the image, file name, size and SHA-256 below come from your upload.'}
        </p>
      )}

      <h2 className="text-2xl font-semibold">Analysis Results</h2>
      <p className="mt-1 font-mono text-sm text-slate-500">ID: {report.analysisId}</p>

      {report.source === 'backend' && (
        <section className="mt-6 rounded-lg border border-slate-800 p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-medium">Understand these results</h3>
              <p className="mt-1 text-sm text-slate-400">
                Claude explains the existing findings; it does not change the verdict or scores.
              </p>
            </div>
            <button
              onClick={async () => {
                setExplaining(true)
                setExplanationError(null)
                try {
                  const result = await explainReport(report.analysisId)
                  setExplanation(result.explanation)
                } catch (err) {
                  setExplanationError(err instanceof Error ? err.message : 'Could not get an explanation.')
                } finally {
                  setExplaining(false)
                }
              }}
              disabled={explaining}
              className="rounded bg-violet-700 px-4 py-2 text-sm font-medium hover:bg-violet-600 disabled:opacity-50"
            >
              {explaining ? 'Generating...' : 'Explain with Claude'}
            </button>
          </div>
          {explanationError && (
            <p className="mt-4 rounded border border-amber-900 bg-amber-950 p-3 text-sm text-amber-300">
              {explanationError}
            </p>
          )}
          {explanation && (
            <div className="mt-4 whitespace-pre-wrap border-t border-slate-800 pt-4 text-sm leading-6 text-slate-300">
              {explanation}
            </div>
          )}
        </section>
      )}

      <div className={`mt-6 rounded-lg border p-5 ${verdictStyle[report.verdict].box}`}>
        <p className="text-lg font-semibold">{verdictStyle[report.verdict].label}</p>
        <p className="mt-1 text-sm opacity-90">{report.verdictSummary}</p>
      </div>

      <h3 className="mt-8 text-lg font-semibold">Visual evidence</h3>
      <div className="mt-3">
        <HeatmapViewer
          imageUrl={uploaded ? (uploadUrl ?? demoImageUrl) : demoImageUrl}
          faces={uploaded ? [] : report.faces}
          heatRegions={uploaded ? [] : report.heatmapRegions}
          isDemo={report.source === 'fixture'}
        />
      </div>

      <h3 className="mt-8 text-lg font-semibold">Detectors</h3>
      {report.agreement === 'disagree' && (
        <p className="mt-1 text-sm text-violet-300">The detectors disagree with each other.</p>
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
            <dd>{report.media.width} × {report.media.height}</dd>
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
    faces: [],
    heatmapRegions: [],
    detectors: report.detector_outputs.map((detector, index) => {
      const finding: Verdict =
        detector.raw_score >= 0.65 ? 'suspicious'
          : detector.raw_score >= 0.35 ? 'inconclusive'
            : 'no_indicators'
      return {
        id: `${detector.task}-${index}`,
        name: detector.task === 'ai_generation' ? 'AI-generation detector' : detector.model_name,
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