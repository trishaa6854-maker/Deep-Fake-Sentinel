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
    <div className="max-w-3xl">
      <h2 className="text-2xl font-semibold">Image Analysis</h2>
      <p className="mt-1 text-slate-400">
        Upload an image to check it for AI-generation or manipulation indicators.
      </p>
      <Link to="/results/demo" className="mt-3 inline-block text-sm text-sky-400 hover:underline">
  View sample report (demo data)
</Link>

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
          className={`mt-6 flex h-56 cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed text-slate-400 ${
            dragging ? 'border-sky-500 bg-slate-900' : 'border-slate-700'
          }`}
        >
          <span className="text-lg">Drag and drop an image here</span>
          <span className="mt-1 text-sm">or click to browse (JPG, PNG, WebP, max {MAX_MB} MB)</span>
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
        <div className="mt-6">
          <img
            src={previewUrl}
            alt="Selected upload preview"
            className="max-h-96 rounded-lg border border-slate-800"
          />
          <p className="mt-2 text-sm text-slate-400">
            {file.name} · {(file.size / 1024).toFixed(0)} KB
          </p>
          <div className="mt-4 flex gap-3">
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
              className="rounded bg-sky-600 px-4 py-2 text-sm font-medium hover:bg-sky-500"
            >
              {analyzing ? 'Analyzing...' : 'Analyse image'}
            </button>
            <button
              onClick={clear}
              className="rounded border border-slate-700 px-4 py-2 text-sm hover:bg-slate-900"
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