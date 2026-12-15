import { useEffect, useState } from 'react'
import { analyzeVideo, getJob } from '../lib/api'
import { setBackendReport, setUploadedFile } from '../lib/uploadStore'
import { useNavigate } from 'react-router-dom'

export default function VideoAnalysis() {
  const navigate = useNavigate()
  const [file, setFile] = useState<File | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [progress, setProgress] = useState<string | null>(null)
  const [jobId, setJobId] = useState<string | null>(null)

  useEffect(() => {
    if (!jobId) return
    let active = true
    const poll = async () => {
      try {
        const status = await getJob(jobId)
        if (!active) return
        setProgress(status.progress)
        if (status.status === 'completed' && status.report) {
          setBackendReport(status.report)
          navigate('/results/backend')
        } else if (status.status === 'failed') {
          setError(status.error_message || 'Video analysis failed.')
          setJobId(null)
        } else {
          window.setTimeout(poll, 1500)
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : 'Could not check job status.')
      }
    }
    poll()
    return () => { active = false }
  }, [jobId, navigate])

  async function start() {
    if (!file) return
    setError(null)
    setProgress('Submitting video...')
    try {
      setUploadedFile(file)
      const status = await analyzeVideo(file)
      setJobId(status.job_id)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.')
      setProgress(null)
    }
  }

  return (
    <div className="max-w-3xl">
      <h2 className="text-2xl font-semibold">Video Analysis</h2>
      <p className="mt-1 text-slate-400">Upload an MP4 or QuickTime video for frame-level analysis.</p>
      <label className="mt-6 flex h-40 cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-slate-700 text-slate-400">
        <span>{file ? file.name : 'Choose a video'}</span>
        <span className="mt-1 text-sm">MP4 or MOV, max 100 MB</span>
        <input type="file" accept=".mp4,.mov,video/mp4,video/quicktime" className="hidden" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
      </label>
      {error && <p className="mt-4 rounded border border-red-900 bg-red-950 p-3 text-sm text-red-300">{error}</p>}
      {progress && <p className="mt-4 text-sm text-sky-300">{progress}</p>}
      <button onClick={start} disabled={!file || !!jobId} className="mt-4 rounded bg-sky-600 px-4 py-2 text-sm font-medium disabled:opacity-50">
        {jobId ? 'Analyzing...' : 'Analyse video'}
      </button>
    </div>
  )
}
