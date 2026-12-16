export interface BackendDetector {
  model_name: string
  model_version: string
  task: string
  raw_score: number
  heatmap_url?: string | null
}

export interface BackendReport {
  analysis_id: string
  created_at: string
  media_type: string
  sha256_hash: string
  metadata: Record<string, unknown>
  final_assessment: string
  confidence_note: string
  detector_outputs: BackendDetector[]
  frame_timeline?: Array<{ frame_index: number; timestamp_sec: number; raw_score: number }>
  agreement_summary: string
  limitations: string[]
  heatmap_url?: string | null
  faces?: Array<{ id: string; x: number; y: number; width: number; height: number; score?: number }>
}

export interface JobStatus {
  job_id: string
  status: 'queued' | 'processing' | 'completed' | 'failed'
  progress: string
  sha256_hash: string
  error_message?: string | null
  report?: BackendReport | null
}

export interface ClaudeExplanation {
  explanation: string
  model: string
}

export async function analyzeImage(file: File): Promise<BackendReport> {
  const form = new FormData()
  form.append('file', file)
  const response = await fetch('/api/v1/analyze/image', { method: 'POST', body: form })
  if (!response.ok) throw new Error(await errorMessage(response))
  return response.json()
}

export async function analyzeVideo(file: File): Promise<JobStatus> {
  const form = new FormData()
  form.append('file', file)
  const response = await fetch('/api/v1/analyze/video', { method: 'POST', body: form })
  if (!response.ok) throw new Error(await errorMessage(response))
  return response.json()
}

export async function getJob(jobId: string): Promise<JobStatus> {
  const response = await fetch(`/api/v1/jobs/${jobId}`)
  if (!response.ok) throw new Error(await errorMessage(response))
  return response.json()
}

export async function getModels(): Promise<{ models: Array<{ name: string; version: string; task: string }> }> {
  const response = await fetch('/api/v1/models')
  if (!response.ok) throw new Error(await errorMessage(response))
  return response.json()
}

export async function explainReport(reportId: string): Promise<ClaudeExplanation> {
  const response = await fetch(`/api/v1/reports/${encodeURIComponent(reportId)}/explanation`, {
    method: 'POST',
  })
  if (!response.ok) throw new Error(await errorMessage(response))
  return response.json()
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json()
    return typeof body.detail === 'string' ? body.detail : `Request failed (${response.status})`
  } catch {
    return `Request failed (${response.status})`
  }
}
