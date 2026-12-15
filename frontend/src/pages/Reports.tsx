import { useCallback, useEffect, useState } from 'react'

interface RecordSummary {
  id: string
  status: string
  media_type: string
  sha256_hash: string
  created_at: string
}

export default function Reports() {
  const [reports, setReports] = useState<RecordSummary[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  const loadReports = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const response = await fetch('/api/v1/reports')
      if (!response.ok) throw new Error(`Request failed (${response.status})`)
      const data = await response.json()
      setReports(data.reports)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load reports.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void loadReports() }, [loadReports])

  return (
    <div className="max-w-4xl">
      <div className="page-heading">
        <div><p className="section-kicker">Analysis archive</p><h2>Generated reports</h2></div>
        <span className="item-count">{reports.length} report{reports.length === 1 ? '' : 's'}</span>
      </div>
      {error && <div className="message-error" role="alert">{error} <button className="text-sm font-semibold underline" onClick={() => void loadReports()}>Try again</button></div>}
      {loading && <p className="text-sm text-slate-500" role="status">Loading reports…</p>}
      {!loading && !error && reports.length === 0 && (
        <div className="empty-state">
          <span className="report-icon" aria-hidden="true">PDF</span>
          <h3>No reports yet</h3>
          <p>Your completed image and video analyses will appear here.</p>
        </div>
      )}
      {!loading && !error && reports.length > 0 && <div className="report-list">
        {reports.map((report) => (
          <div key={report.id} className="report-row">
            <div>
              <span className="report-icon">PDF</span>
              <div><p className="font-mono text-sm">{report.id.slice(0, 8)}…</p><p className="mt-1 text-xs text-slate-500">{report.media_type} · {report.status}</p></div>
            </div>
            <a href={`/api/v1/reports/${report.id}/pdf`} className="secondary-link" target="_blank" rel="noreferrer">
              Download PDF
            </a>
          </div>
        ))}
      </div>}
    </div>
  )
}
