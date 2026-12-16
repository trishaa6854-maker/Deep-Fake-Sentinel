import { NavLink, Outlet, useLocation } from 'react-router-dom'
import type { ReactNode } from 'react'

const links = [
  { to: '/', label: 'Dashboard', icon: 'grid' },
  { to: '/image', label: 'Image Analysis', icon: 'image' },
  { to: '/video', label: 'Video Analysis', icon: 'video' },
  { to: '/reports', label: 'Reports', icon: 'file' },
  { to: '/models', label: 'Models', icon: 'cpu' },
]

function Icon({ name }: { name: string }) {
  const paths: Record<string, ReactNode> = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/></>,
    image: <><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8.5" cy="9" r="1.5"/><path d="m21 15-5-5L5 20"/></>,
    video: <><rect x="3" y="5" width="14" height="14" rx="3"/><path d="m17 10 4-2v8l-4-2z"/></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h6"/></>,
    cpu: <><rect x="7" y="7" width="10" height="10" rx="2"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/><rect x="10" y="10" width="4" height="4" rx=".5"/></>,
  }
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" className="h-[18px] w-[18px]">{paths[name]}</svg>
}

export default function Layout() {
  const location = useLocation()
  const title = links.find((l) => l.to === location.pathname)?.label

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><span /></div>
          <div>
            <p>DeepFake</p>
            <strong>Sentinel</strong>
          </div>
        </div>
        <nav className="nav-list" aria-label="Main navigation">
          {links.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.to === '/'}
              title={l.label}
              aria-label={l.label}
              className={({ isActive }) =>
                `nav-item ${isActive ? 'nav-item-active' : ''}`
              }
            >
              <Icon name={l.icon} />
              {l.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-status">
          <span className="status-dot" />
          <div><strong>System operational</strong><small>All detectors online</small></div>
        </div>
      </aside>
      <section className="workspace">
        <header className="topbar">
          <div>
            <p className="eyebrow">Forensic workspace</p>
            <h1>{title || 'Analysis Results'}</h1>
          </div>
          <div className="topbar-actions">
            <span className="secure-badge">Secure session</span>
          </div>
        </header>
        <main className="content">
          <Outlet />
        </main>
      </section>
    </div>
  )
}
