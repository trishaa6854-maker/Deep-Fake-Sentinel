import { useState } from 'react'
import type { FaceBox, HeatRegion } from '../types/report'

interface Props {
  imageUrl: string
  heatmapImageUrl?: string | null
  faces: FaceBox[]
  heatRegions: HeatRegion[]
  isDemo: boolean
}

export default function HeatmapViewer({
  imageUrl,
  heatmapImageUrl,
  faces,
  heatRegions,
  isDemo,
}: Props) {
  const [showHeat, setShowHeat] = useState(true)
  const [showFaces, setShowFaces] = useState(true)
  const [opacity, setOpacity] = useState(85)

  const heatBackground = heatRegions
    .map(
      (r) =>
        `radial-gradient(circle at ${r.x * 100}% ${r.y * 100}%, rgba(239,68,68,${r.intensity}) 0%, rgba(245,158,11,${r.intensity * 0.5}) ${r.radius * 50}%, transparent ${r.radius * 100}%)`,
    )
    .join(', ')

  return (
    <div>
      <div className="relative inline-block overflow-hidden rounded-lg border border-slate-800">
        <img src={imageUrl} alt="Analysed media" className="block max-h-96" />

        {showHeat && heatmapImageUrl && (
          <img
            src={heatmapImageUrl}
            alt="Grad-CAM attribution overlay"
            className="pointer-events-none absolute inset-0 h-full w-full object-cover"
            style={{ opacity: opacity / 100 }}
          />
        )}

        {showHeat && !heatmapImageUrl && heatRegions.length > 0 && (
          <div
            className="pointer-events-none absolute inset-0"
            style={{ background: heatBackground, opacity: opacity / 100 }}
          />
        )}

        {showFaces &&
          faces.map((f, i) => (
            <div
              key={f.id}
              className="pointer-events-none absolute border-2 border-sky-400"
              style={{
                left: `${f.x * 100}%`,
                top: `${f.y * 100}%`,
                width: `${f.width * 100}%`,
                height: `${f.height * 100}%`,
              }}
            >
              <span className="absolute -top-5 left-0 bg-sky-400 px-1 text-xs text-slate-950">
                Face {i + 1}
              </span>
            </div>
          ))}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} />
          Attribution heatmap
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={showFaces} onChange={(e) => setShowFaces(e.target.checked)} />
          Face boxes ({faces.length})
        </label>
        <label className="flex items-center gap-2">
          Opacity
          <input
            type="range"
            min={0}
            max={100}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
          />
        </label>
      </div>

      <p className="mt-2 text-xs text-slate-500">
        Heatmaps show where the model's attention was, not proven manipulated pixels.
        {isDemo && ' The overlay shown here is a fake demo pattern.'}
      </p>
    </div>
  )
}
