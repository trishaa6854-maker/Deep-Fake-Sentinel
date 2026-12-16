import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { setUploadedFile } from '../lib/uploadStore'
import { analyzeImage } from '../lib/api'
import { setBackendReport } from '../lib/uploadStore'
const ALLOWED = ['image/jpeg', 'image/png', 'image/webp']
const MAX_MB = 10

export default function ImageAnalysis() {
    const navigate = useNavigate()
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)

  // Free the preview from memory when it changes or the page closes
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function handleFile(f: File | undefined) {
    setMessage(null)
    if (!f) return
    if (!ALLOWED.includes(f.type)) {
      setError('Unsupported file type. Please upload a JPG, PNG or WebP image.')
      return
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`File is too large. Maximum size is ${MAX_MB} MB.`)
      return
    }
    setError(null)
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
  }

  function clear() {
    setFile(null)
    setPreviewUrl(null)
    setError(null)
    setMessage(null)
  }

  return (
    <div className="image-analysis-page max-w-4xl">
      <div className="page-heading">
        <div><p className="section-kicker">Image forensics</p><h2>Upload source media</h2></div>
        <Link to="/results/demo" className="secondary-link" aria-label="View sample report (demo data)">
          View sample report <span aria-hidden="true">↗</span>
        </Link>
      </div>
      <p className="analysis-intro">
        Upload an image to check it for AI-generation or manipulation indicators.
      </p>

      {!file && (
        <label
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragging(false)
            handleFile(e.dataTransfer.files[0])
          }}
          className={`upload-zone image-upload ${dragging ? 'upload-zone-active' : ''}`}
        >
          <div className="upload-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
              <rect x="3" y="4" width="18" height="16" rx="3" />
              <circle cx="8.5" cy="9" r="1.5" />
              <path d="m21 15-5-5L5 20" />
            </svg>
          </div>
          <strong>{dragging ? 'Release to add image' : 'Drop an image here or browse'}</strong>
          <span>JPG, PNG or WebP · max {MAX_MB} MB</span>
          <input
            type="file"
            accept=".jpg,.jpeg,.png,.webp"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
        </label>
      )}

      {error && (
        <p className="mt-4 rounded border border-red-900 bg-red-950 p-3 text-sm text-red-300">
          {error}
        </p>
      )}

      {file && previewUrl && (
        <div className="image-preview-flow">
          <img
            src={previewUrl}
            alt="Selected upload preview"
            className="image-preview"
          />
          <p className="image-file-summary">
            {file.name} · {(file.size / 1024).toFixed(0)} KB
          </p>
          <div className="action-row">
            <button
              onClick={async () => {
                setAnalyzing(true)
                setError(null)
                try {
                  setUploadedFile(file)
                  const report = await analyzeImage(file)
                  setBackendReport(report)
                  navigate('/results/backend')
                } catch (err) {
                  setError(err instanceof Error ? err.message : 'Analysis failed.')
                } finally {
                  setAnalyzing(false)
                }
              }}
              disabled={analyzing}
              className="primary-button"
            >
              {analyzing ? 'Analyzing...' : 'Analyze image'}
            </button>
            <button
              onClick={clear}
              className="secondary-button"
            >
              Choose another
            </button>
          </div>
          {message && (
            <p className="mt-4 rounded border border-amber-900 bg-amber-950 p-3 text-sm text-amber-300">
              {message}
            </p>
          )}
        </div>
      )}
    </div>
  )
}