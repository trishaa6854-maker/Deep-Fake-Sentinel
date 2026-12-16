import { useEffect, useState } from 'react'
import { analyzeVideo, getJob } from '../lib/api'
import { setBackendReport, setUploadedFile } from '../lib/uploadStore'
import { useNavigate } from 'react-router-dom'

const MAX_BYTES = 100 * 1024 * 1024

export default function VideoAnalysis() {
  const navigate = useNavigate()
  const [file, setFile] = useState<File | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [progress, setProgress] = useState<string | null>(null)
  const [jobId, setJobId] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)

  function chooseFile(nextFile?: File) {
    setError(null)
    if (!nextFile) return
    const extension = nextFile.name.split('.').pop()?.toLowerCase()
    if (!['mp4', 'mov'].includes(extension ?? '')) {
      setError('Unsupported file type. Please upload an MP4 or MOV video.')
      return
    }
    if (nextFile.size > MAX_BYTES) {
      setError('File is too large. Maximum size is 100 MB.')
      return
    }
    setFile(nextFile)
  }

  useEffect(() => {
    if (!jobId) return
    let active = true
    let timer = 0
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
          setProgress(null)
          setJobId(null)
        } else {
          timer = window.setTimeout(poll, 1500)
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : 'Could not check job status.')
          setProgress(null)
          setJobId(null)
        }
      }
    }
    poll()
    return () => { active = false; window.clearTimeout(timer) }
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
    <div className="max-w-4xl">
      <div className="page-heading">
        <div><p className="section-kicker">Video forensics</p><h2>Upload source media</h2></div>
      </div>
      <label
        className={`upload-zone video-upload ${dragging ? 'upload-zone-active' : ''}`}
        onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files[0]) }}
      >
        <div className="upload-icon">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><rect x="3" y="5" width="14" height="14" rx="3"/><path d="m17 10 4-2v8l-4-2z"/></svg>
        </div>
        <strong>{dragging ? 'Release to add video' : file ? file.name : 'Drop a video here or browse'}</strong>
        <span>MP4 or MOV · max 100 MB</span>
        <input type="file" accept=".mp4,.mov,video/mp4,video/quicktime" className="hidden" onChange={(event) => chooseFile(event.target.files?.[0])} />
      </label>
      {error && <p className="message-error" role="alert">{error}</p>}
      {progress && <div className="progress-panel" role="status"><span className="progress-spinner" /><div><strong>{progress}</strong><small>Frame extraction and detector inference</small></div></div>}
      {file && !jobId && <div className="action-row">
        <button onClick={start} className="primary-button">Analyse video</button>
        <button onClick={() => { setFile(null); setError(null); setProgress(null) }} className="secondary-button">Choose another</button>
      </div>}
    </div>
  )
}
