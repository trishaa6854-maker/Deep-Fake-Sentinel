import { Link } from 'react-router-dom'

export default function Dashboard() {
  return (
    <div className="max-w-3xl">
      <h2 className="text-2xl font-semibold">Dashboard</h2>
      <p className="mt-2 text-slate-400">Run forensic media analysis and review generated reports.</p>
      <div className="mt-6 grid gap-4 sm:grid-cols-2">
        <Link to="/image" className="rounded-lg border border-slate-800 p-5 hover:border-sky-700">
          <p className="font-medium">Analyze an image</p>
          <p className="mt-1 text-sm text-slate-400">Upload JPG, PNG or WebP</p>
        </Link>
        <Link to="/video" className="rounded-lg border border-slate-800 p-5 hover:border-sky-700">
          <p className="font-medium">Analyze a video</p>
          <p className="mt-1 text-sm text-slate-400">Upload MP4 or QuickTime</p>
        </Link>
      </div>
    </div>
  )
}
