import { useEffect, useState } from 'react'
import { getModels } from '../lib/api'

export default function Models() {
  const [models, setModels] = useState<Array<{ name: string; version: string; task: string }> | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    getModels().then((data) => setModels(data.models)).catch((err) => setError(err.message))
  }, [])

  return (
    <div className="max-w-3xl">
      <h2 className="text-2xl font-semibold">Models</h2>
      {error && <p className="mt-4 text-sm text-red-300">{error}</p>}
      {models && <div className="mt-6 grid gap-4 sm:grid-cols-2">{models.map((model) => (
        <div key={model.task} className="rounded-lg border border-slate-800 p-4">
          <p className="font-medium">{model.name}</p>
          <p className="mt-1 text-sm text-slate-400">{model.version}</p>
          <p className="mt-2 text-xs text-sky-400">{model.task}</p>
        </div>
      ))}</div>}
    </div>
  )
}
