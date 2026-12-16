export default function PagePlaceholder({ title }: { title: string }) {
  return (
    <div>
      <h2 className="text-2xl font-semibold">{title}</h2>
      <p className="mt-2 text-slate-400">This page is under construction.</p>
    </div>
  )
}