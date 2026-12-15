import { useEffect, useState } from 'react'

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
  useEffect(() => {
    fetch('/api/v1/reports')
      .then(async (response) => {
        if (!response.ok) throw new Error(`Request failed (${response.status})`)
        return response.json()
      })
      .then((data) => setReports(data.reports))
      .catch((err) => setError(err.message))
  }, [])

  return (
    <div className="max-w-3xl">
      <h2 className="text-2xl font-semibold">Reports</h2>
      {error && <p className="mt-4 text-sm text-red-300">{error}</p>}
      <div className="mt-6 space-y-3">
        {reports.map((report) => (
          <div key={report.id} className="flex items-center justify-between rounded-lg border border-slate-800 p-4">
            <div>
              <p className="font-mono text-sm">{report.id}</p>
              <p className="mt-1 text-xs text-slate-400">{report.media_type} · {report.status}</p>
            </div>
            <a href={`/api/v1/reports/${report.id}/pdf`} className="text-sm text-sky-400 hover:underline" target="_blank" rel="noreferrer">
              Download PDF
            </a>
          </div>
        ))}
        {!error && reports.length === 0 && <p className="text-sm text-slate-400">No completed reports yet.</p>}
      </div>
    </div>
  )
}
