import { useEffect, useMemo, useState } from 'react'
import type { BackendReport } from '../lib/api'
import './Reports.css'

interface RecordSummary {
  id: string
  status: string
  media_type: string
  sha256_hash: string
  created_at: string
  report_json?: BackendReport | null
}

type ReportTab = 'overview' | 'evidence'

const verdictTone = (assessment: string) => {
  if (assessment.toLowerCase().includes('suspicious')) {
    return {
      label: 'Suspicious indicators',
      color: 'text-[#f0aaa5]',
      dot: 'bg-[#f0aaa5]',
      border: 'border-[#6c3e3a]',
      panel: 'bg-[#2a1c1b]',
    }
  }
  if (assessment.toLowerCase().includes('inconclusive')) {
    return {
      label: 'Inconclusive',
      color: 'text-[#e1c397]',
      dot: 'bg-[#e1c397]',
      border: 'border-[#594933]',
      panel: 'bg-[#292318]',
    }
  }
  return {
    label: 'No strong indicators',
    color: 'text-[#b7d9bc]',
    dot: 'bg-[#8bbc96]',
    border: 'border-[#38513d]',
    panel: 'bg-[#1d2a20]',
  }
}

function formatDate(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(date)
}

function Icon({
  name,
  className = 'h-4 w-4',
}: {
  name: 'search' | 'file' | 'download' | 'minus' | 'plus' | 'clock' | 'check'
  className?: string
}) {
  const common = {
    className,
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.7,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    viewBox: '0 0 24 24',
    'aria-hidden': true as const,
  }
  if (name === 'search') return <svg {...common}><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 4.4 4.4" /></svg>
  if (name === 'file') return <svg {...common}><path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10z" /><path d="M13 3v7h7M8 15h8M8 18h5" /></svg>
  if (name === 'download') return <svg {...common}><path d="M12 3v12m0 0 4-4m-4 4-4-4" /><path d="M5 17v3h14v-3" /></svg>
  if (name === 'minus') return <svg {...common}><path d="M5 12h14" /></svg>
  if (name === 'plus') return <svg {...common}><path d="M12 5v14m-7-7h14" /></svg>
  if (name === 'clock') return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>
  return <svg {...common}><path d="m5 12 4 4L19 6" /></svg>
}

export default function Reports() {
  const [reports, setReports] = useState<RecordSummary[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [activeReport, setActiveReport] = useState<BackendReport | null>(null)
  const [query, setQuery] = useState('')
  const [tab, setTab] = useState<ReportTab>('overview')
  const [zoom, setZoom] = useState(100)
  const [loadingList, setLoadingList] = useState(true)
  const [loadingReport, setLoadingReport] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetch('/api/v1/reports')
      .then(async (response) => {
        if (!response.ok) throw new Error(`Request failed (${response.status})`)
        return response.json()
      })
      .then((data: { reports: RecordSummary[] }) => {
        if (cancelled) return
        const complete = data.reports.filter((report) => report.status === 'completed' && report.report_json)
        setReports(data.reports)
        if (complete.length) setSelectedId(complete[0].id)
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Could not load reports.')
      })
      .finally(() => {
        if (!cancelled) setLoadingList(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!selectedId) {
      setActiveReport(null)
      return
    }
    let cancelled = false
    setLoadingReport(true)
    setError(null)
    fetch(`/api/v1/reports/${selectedId}`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`Could not open report (${response.status})`)
        return response.json() as Promise<BackendReport>
      })
      .then((report) => {
        if (!cancelled) setActiveReport(report)
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Could not open report.')
      })
      .finally(() => {
        if (!cancelled) setLoadingReport(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedId])

  const filteredReports = useMemo(() => {
    const term = query.trim().toLowerCase()
    if (!term) return reports
    return reports.filter((report) => `${report.id} ${report.media_type} ${report.status}`.toLowerCase().includes(term))
  }, [query, reports])

  const completedCount = reports.filter((report) => report.status === 'completed').length
  const tone = activeReport ? verdictTone(activeReport.final_assessment) : null

  return (
    <div className="report-workspace text-[#e7ebe5]">
      <div className="page-heading flex-wrap gap-4">
        <div>
          <p className="section-kicker">Sentinel / Archive</p>
          <h2>Analysis reports</h2>
          <p className="mt-1.5 text-sm text-[#98a194]">Review findings and prepare a clean report for export.</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="hidden rounded-[9px] border border-[#2a302a] bg-[#171b17] px-4 py-2 sm:block">
            <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-[#98a194]">Completed</p>
            <p className="mt-0.5 text-sm font-semibold text-[#e7ebe5]">
              {completedCount.toString().padStart(2, '0')} <span className="font-normal text-[#727a70]">/ archive</span>
            </p>
          </div>
          <button
            type="button"
            disabled={!activeReport || loadingReport}
            onClick={() => window.print()}
            className="primary-button inline-flex items-center gap-2"
          >
            <Icon name="download" /> Export PDF
          </button>
        </div>
      </div>

      <div className="grid overflow-hidden rounded-[14px] border border-[#2a302a] bg-[#171b17] lg:grid-cols-[300px_minmax(0,1fr)]">
        <aside className="flex flex-col border-b border-[#2a302a] bg-[#141814] lg:border-b-0 lg:border-r">
          <div className="border-b border-[#2a302a] p-4">
            <div className="mb-3 flex items-center justify-between">
              <p className="text-[10px] font-bold uppercase tracking-[0.13em] text-[#98a194]">Your reports</p>
              <span className="rounded border border-[#2a302a] bg-[#171b17] px-2 py-0.5 font-mono text-[10px] text-[#9aa397]">
                {reports.length}
              </span>
            </div>
            <label className="flex items-center gap-2.5 rounded-[8px] border border-[#2a302a] bg-[#101310] px-3 py-2 text-[#98a194] focus-within:border-[#83b891]">
              <Icon name="search" className="h-4 w-4 shrink-0" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search by ID or media..."
                className="w-full bg-transparent text-xs text-[#e7ebe5] outline-none placeholder:text-[#687366]"
              />
            </label>
          </div>

          <div className="max-h-[38vh] flex-1 overflow-y-auto p-3 lg:max-h-[calc(100vh-280px)]">
            {loadingList && (
              <div className="space-y-2 p-1">
                {[1, 2, 3].map((item) => (
                  <div key={item} className="h-[74px] animate-pulse rounded-[9px] bg-[#1c221c]" />
                ))}
              </div>
            )}

            {!loadingList &&
              filteredReports.map((report) => {
                const isSelected = selectedId === report.id
                const assessment = report.report_json?.final_assessment
                const itemTone = assessment ? verdictTone(assessment) : null
                return (
                  <button
                    key={report.id}
                    onClick={() => setSelectedId(report.id)}
                    className={`mb-1.5 w-full rounded-[9px] border p-3 text-left transition ${
                      isSelected
                        ? 'border-[#34483a] bg-[#1d291f]'
                        : 'border-transparent hover:border-[#2a302a] hover:bg-[#1c221c]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex min-w-0 items-center gap-2.5">
                        <span
                          className={`grid h-9 w-9 shrink-0 place-items-center rounded-[8px] border ${
                            isSelected
                              ? 'border-[#354638] bg-[#202b22] text-[#a0d0a9]'
                              : 'border-[#2a302a] bg-[#171b17] text-[#98a194]'
                          }`}
                        >
                          <Icon name="file" />
                        </span>
                        <div className="min-w-0">
                          <p className="truncate font-mono text-[11px] text-[#e7ebe5]">{report.id}</p>
                          <p className="mt-1 truncate text-[10px] uppercase tracking-wider text-[#98a194]">
                            {report.media_type}
                          </p>
                        </div>
                      </div>
                      <span
                        className={`mt-1 h-2 w-2 shrink-0 rounded-full ${
                          report.status === 'completed' ? itemTone?.dot ?? 'bg-[#8bbc96]' : 'bg-[#687366]'
                        }`}
                      />
                    </div>
                    <div className="mt-2.5 flex items-center justify-between text-[10px] text-[#8a9187]">
                      <span>{formatDate(report.created_at)}</span>
                      <span className={report.status === 'completed' ? itemTone?.color ?? 'text-[#a6cbaa]' : 'text-[#8a9187]'}>
                        {assessment ? itemTone?.label : report.status}
                      </span>
                    </div>
                  </button>
                )
              })}

            {!loadingList && filteredReports.length === 0 && (
              <div className="px-4 py-12 text-center">
                <span className="mx-auto grid h-11 w-11 place-items-center rounded-[10px] border border-[#354638] bg-[#202a21] text-[#a8c5aa]">
                  <Icon name="file" className="h-5 w-5" />
                </span>
                <p className="mt-4 text-sm font-medium text-[#dce3da]">
                  {query ? 'No matching reports' : 'Nothing in the archive yet'}
                </p>
                <p className="mx-auto mt-1 max-w-[200px] text-xs leading-5 text-[#98a194]">
                  {query ? 'Try another ID or media type.' : 'Completed analyses will appear here, ready to review and export.'}
                </p>
              </div>
            )}
          </div>

          <div className="hidden border-t border-[#2a302a] p-3.5 lg:block">
            <div className="flex items-center gap-2 text-[10px] text-[#98a194]">
              <Icon name="check" className="h-3.5 w-3.5 text-[#83b891]" /> Reports stored locally in this workspace
            </div>
          </div>
        </aside>

        <main className="min-w-0 bg-[radial-gradient(ellipse_at_50%_0%,rgba(131,184,145,0.06),transparent_50%)] px-4 py-6 sm:px-7 lg:px-9">
          <div className="mx-auto max-w-[820px]">
            <div className="mb-5 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-1 rounded-[9px] border border-[#2a302a] bg-[#141814] p-1">
                <button
                  onClick={() => setTab('overview')}
                  className={`rounded-[7px] px-3.5 py-1.5 text-xs font-semibold transition ${
                    tab === 'overview'
                      ? 'border border-[#34483a] bg-[#1d291f] text-[#d6e9d9]'
                      : 'text-[#9aa397] hover:text-[#e7ebe5]'
                  }`}
                >
                  Overview
                </button>
                <button
                  onClick={() => setTab('evidence')}
                  className={`rounded-[7px] px-3.5 py-1.5 text-xs font-semibold transition ${
                    tab === 'evidence'
                      ? 'border border-[#34483a] bg-[#1d291f] text-[#d6e9d9]'
                      : 'text-[#9aa397] hover:text-[#e7ebe5]'
                  }`}
                >
                  Evidence & notes
                </button>
              </div>

              <div className="flex items-center gap-1 rounded-[9px] border border-[#2a302a] bg-[#141814] p-1">
                <button
                  aria-label="Zoom out"
                  onClick={() => setZoom((value) => Math.max(85, value - 5))}
                  className="grid h-7 w-7 place-items-center rounded-[6px] text-[#9aa397] hover:bg-[#1c221c] hover:text-[#e7ebe5]"
                >
                  <Icon name="minus" className="h-3.5 w-3.5" />
                </button>
                <span className="w-10 text-center font-mono text-[10px] text-[#9aa397]">{zoom}%</span>
                <button
                  aria-label="Zoom in"
                  onClick={() => setZoom((value) => Math.min(110, value + 5))}
                  className="grid h-7 w-7 place-items-center rounded-[6px] text-[#9aa397] hover:bg-[#1c221c] hover:text-[#e7ebe5]"
                >
                  <Icon name="plus" className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            {error && (
              <div className="message-error mb-4" role="alert">
                {error}
              </div>
            )}

            {loadingReport && (
              <div className="mx-auto max-w-[720px] animate-pulse rounded-[14px] border border-[#2a302a] bg-[#141814] p-8">
                <div className="h-4 w-28 rounded bg-[#1f261f]" />
                <div className="mt-8 h-10 w-2/3 rounded bg-[#1f261f]" />
                <div className="mt-3 h-4 w-1/2 rounded bg-[#1c221c]" />
                <div className="mt-12 h-32 rounded-xl bg-[#1c221c]" />
              </div>
            )}

            {!loadingReport && !activeReport && (
              <div className="mx-auto flex min-h-[480px] max-w-[720px] flex-col items-center justify-center rounded-[14px] border border-dashed border-[#343c34] bg-[#141814]/70 px-8 text-center">
                <div className="grid h-14 w-14 place-items-center rounded-[12px] border border-[#354638] bg-[#202b22] text-[#a0d0a9]">
                  <Icon name="file" className="h-6 w-6" />
                </div>
                <p className="mt-5 text-base font-semibold text-[#e7ebe5]">Your report preview</p>
                <p className="mt-2 max-w-sm text-xs leading-6 text-[#98a194]">
                  Choose a completed analysis from the archive to inspect its findings and prepare a PDF.
                </p>
                {!reports.length && !loadingList && (
                  <p className="mt-4 rounded-[8px] border border-[#2a302a] bg-[#171b17] px-3 py-2 text-[11px] text-[#9aa397]">
                    Run an image or video analysis to create your first report.
                  </p>
                )}
              </div>
            )}

            {!loadingReport && activeReport && tone && (
              <article
                className="pdf-preview mx-auto max-w-[720px] overflow-hidden rounded-[14px] border border-[#2d3b30] bg-[#141814] shadow-[0_24px_70px_rgba(0,0,0,0.35)]"
                style={{ zoom: `${zoom}%` }}
              >
                <div className="pdf-document px-6 py-7 sm:px-10 sm:py-9">
                  <div className="flex items-center justify-between border-b border-[#2a302a] pb-5">
                    <div className="flex items-center gap-3">
                      <span className="grid h-9 w-9 place-items-center rounded-[10px] bg-[#315d3d]">
                        <span className="h-3 w-3 rotate-45 rounded-[2px] border-[1.8px] border-white" />
                      </span>
                      <div>
                        <p className="text-xs font-bold tracking-[0.12em] text-[#e7ebe5]">DEEPFAKE SENTINEL</p>
                        <p className="mt-0.5 text-[9px] font-semibold uppercase tracking-[0.18em] text-[#83b891]">
                          Media forensics
                        </p>
                      </div>
                    </div>
                    <div className="text-right">
                      <p className="text-[9px] uppercase tracking-[0.16em] text-[#98a194]">Analysis record</p>
                      <p className="mt-1 font-mono text-[10px] text-[#c7cec5]">{activeReport.analysis_id.slice(0, 12)}</p>
                    </div>
                  </div>

                  <div className="mt-7 flex flex-wrap items-end justify-between gap-4">
                    <div>
                      <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#83b891]">Forensic report</p>
                      <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#e7ebe5] sm:text-3xl">
                        Media analysis
                      </h1>
                      <p className="mt-2 flex items-center gap-1.5 text-xs text-[#98a194]">
                        <Icon name="clock" className="h-3.5 w-3.5" /> Generated {formatDate(activeReport.created_at)}
                      </p>
                    </div>
                    <span className="rounded-[7px] border border-[#2a302a] bg-[#171b17] px-3 py-1.5 font-mono text-[10px] text-[#a8b0a5]">
                      {activeReport.media_type.toUpperCase()}
                    </span>
                  </div>

                  <section className={`mt-6 rounded-[11px] border ${tone.border} ${tone.panel} p-5 sm:p-6`}>
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <p className="text-[9px] font-bold uppercase tracking-[0.18em] text-[#98a194]">Final assessment</p>
                      <span
                        className={`inline-flex items-center gap-2 rounded-full border ${tone.border} bg-[#101310]/40 px-2.5 py-1 text-[10px] font-medium ${tone.color}`}
                      >
                        <span className={`h-1.5 w-1.5 rounded-full ${tone.dot}`} />
                        {tone.label}
                      </span>
                    </div>
                    <h2 className={`mt-3.5 text-xl font-semibold tracking-tight ${tone.color}`}>
                      {activeReport.final_assessment}
                    </h2>
                    <p className="mt-2 max-w-2xl text-xs leading-6 text-[#dce2d9]">{activeReport.confidence_note}</p>
                  </section>

                  {tab === 'overview' ? (
                    <>
                      <section className="mt-8">
                        <div className="mb-3.5 flex items-end justify-between">
                          <div>
                            <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#98a194]">
                              Signal breakdown
                            </p>
                            <h3 className="mt-1 text-sm font-semibold text-[#e7ebe5]">Detector findings</h3>
                          </div>
                          <span className="text-[10px] text-[#98a194]">Raw model scores · 0 to 1</span>
                        </div>
                        <div className="overflow-hidden rounded-[10px] border border-[#2a302a] bg-[#171b17]">
                          {activeReport.detector_outputs.map((detector, index) => (
                            <div
                              key={`${detector.task}-${detector.model_name}`}
                              className={`grid grid-cols-[minmax(0,1fr)_auto] gap-4 p-4 sm:grid-cols-[minmax(0,1fr)_170px_50px] sm:items-center ${
                                index ? 'border-t border-[#2a302a]' : ''
                              }`}
                            >
                              <div className="min-w-0">
                                <p className="truncate text-xs font-semibold text-[#e7ebe5]">{detector.model_name}</p>
                                <p className="mt-1 truncate text-[10px] text-[#98a194]">
                                  {detector.task.replaceAll('_', ' ')} <span className="px-1 text-[#687366]">/</span>{' '}
                                  {detector.model_version}
                                </p>
                              </div>
                              <div className="col-span-2 h-1.5 overflow-hidden rounded-full bg-[#242c24] sm:col-span-1">
                                <div
                                  className="h-full rounded-full bg-gradient-to-r from-[#527c5d] to-[#9bcba3]"
                                  style={{ width: `${Math.max(2, detector.raw_score * 100)}%` }}
                                />
                              </div>
                              <span className="font-mono text-xs text-[#d0d6ce]">{detector.raw_score.toFixed(3)}</span>
                            </div>
                          ))}
                          {!activeReport.detector_outputs.length && (
                            <p className="p-4 text-xs text-[#98a194]">No detector output recorded.</p>
                          )}
                        </div>
                        <p className="mt-2 text-[10px] leading-5 text-[#98a194]">
                          Scores are uncalibrated model indicators and should not be read as probabilities.
                        </p>
                      </section>

                      {activeReport.heatmap_url ? (
                        <section className="mt-8">
                          <div className="mb-3">
                            <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#98a194]">
                              Spatial attribution
                            </p>
                            <h3 className="mt-1 text-sm font-semibold text-[#e7ebe5]">Combined Grad-CAM overlay</h3>
                          </div>
                          <div className="overflow-hidden rounded-[10px] border border-[#2a302a] bg-[#111411] p-3">
                            <img
                              src={activeReport.heatmap_url}
                              alt="Combined Grad-CAM attribution heatmap"
                              className="mx-auto max-h-64 rounded-lg object-contain"
                            />
                          </div>
                        </section>
                      ) : null}

                      {activeReport.frame_timeline?.length ? (
                        <section className="mt-8">
                          <div className="mb-3">
                            <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#98a194]">Video samples</p>
                            <h3 className="mt-1 text-sm font-semibold text-[#e7ebe5]">Frame signal trace</h3>
                          </div>
                          <div className="flex h-24 items-end gap-1 rounded-[10px] border border-[#2a302a] bg-[#111411] px-3 pb-3 pt-5">
                            {activeReport.frame_timeline.map((point) => (
                              <div
                                key={point.frame_index}
                                title={`Frame ${point.frame_index} · ${point.raw_score.toFixed(3)}`}
                                className="group relative flex-1 rounded-t-sm bg-gradient-to-t from-[#315d3d] to-[#9bcba3] transition hover:brightness-110"
                                style={{ height: `${Math.max(8, point.raw_score * 100)}%` }}
                              />
                            ))}
                          </div>
                          <div className="mt-2 flex justify-between text-[9px] text-[#98a194]">
                            <span>{activeReport.frame_timeline.length} sampled frames</span>
                            <span>Raw anomaly score</span>
                          </div>
                        </section>
                      ) : null}
                    </>
                  ) : (
                    <>
                      <section className="mt-8">
                        <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#98a194]">Evidence record</p>
                        <h3 className="mt-1 text-sm font-semibold text-[#e7ebe5]">Media and integrity</h3>
                        <div className="mt-3.5 grid gap-px overflow-hidden rounded-[10px] border border-[#2a302a] bg-[#2a302a] sm:grid-cols-2">
                          <Meta label="Media type" value={activeReport.media_type} />
                          <Meta label="Created at" value={formatDate(activeReport.created_at)} />
                          {Object.entries(activeReport.metadata).map(([key, value]) => (
                            <Meta key={key} label={key.replaceAll('_', ' ')} value={String(value)} />
                          ))}
                          <div className="col-span-full bg-[#171b17] p-4">
                            <p className="text-[9px] uppercase tracking-[0.14em] text-[#98a194]">SHA-256 fingerprint</p>
                            <p className="mt-2 break-all font-mono text-[10px] leading-5 text-[#d0d6ce]">
                              {activeReport.sha256_hash}
                            </p>
                          </div>
                        </div>
                      </section>

                      <section className="mt-8">
                        <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#98a194]">
                          Cross-signal summary
                        </p>
                        <h3 className="mt-1 text-sm font-semibold text-[#e7ebe5]">Detector agreement</h3>
                        <p className="mt-3 rounded-[10px] border border-[#2a302a] bg-[#171b17] p-4 text-xs leading-6 text-[#d0d6ce]">
                          {activeReport.agreement_summary}
                        </p>
                      </section>

                      <section className="mt-8">
                        <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#98a194]">Read with care</p>
                        <h3 className="mt-1 text-sm font-semibold text-[#e7ebe5]">Interpretation notes</h3>
                        <ul className="mt-3 space-y-2">
                          {activeReport.limitations.map((limitation) => (
                            <li
                              key={limitation}
                              className="flex gap-2.5 rounded-[9px] border border-[#2a302a] bg-[#171b17] p-3 text-[11px] leading-5 text-[#a2ab9f]"
                            >
                              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#83b891]" />
                              {limitation}
                            </li>
                          ))}
                        </ul>
                      </section>
                    </>
                  )}

                  <div className="mt-9 flex flex-wrap items-center justify-between gap-3 border-t border-[#2a302a] pt-4 text-[9px] text-[#98a194]">
                    <span>
                      DEEPFAKE SENTINEL <span className="px-1.5 text-[#687366]">/</span> RESEARCH REPORT
                    </span>
                    <span>Report ID {activeReport.analysis_id}</span>
                  </div>
                </div>

                <div className="flex items-center justify-between border-t border-[#2a302a] bg-[#101310] px-6 py-3 text-[10px] text-[#98a194] sm:px-10">
                  <span>Preview · {tab === 'overview' ? 'Overview' : 'Evidence & notes'}</span>
                  <span>Use Export PDF to save this view</span>
                </div>
              </article>
            )}
          </div>
        </main>
      </div>
    </div>
  )
}

function Meta({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-[#171b17] p-4">
      <p className="text-[9px] uppercase tracking-[0.14em] text-[#98a194]">{label}</p>
      <p className="mt-2 break-words text-xs text-[#d0d6ce]">{value}</p>
    </div>
  )
}
